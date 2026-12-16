"""Validate the SDTC handoff without changing the optimizer or compressor."""
from copy import deepcopy

def checked_compression(packet, request_id, attachments, response):
    expected = deepcopy(packet)
    expected["request_id"] = request_id
    result = response["packet"]
    compressed = result["compression_input"]
    units = compressed["compression_units"]
    source = expected["compression_units"]
    metrics = result["metrics"]
    # Count exact UTF-8 content bytes of the task prompts, before and after SDTC.
    # Protocol envelopes, request metadata and provider instructions are excluded.
    before_bytes = sum(len(u["prompt"].encode("utf-8")) for u in source)
    after_bytes = 0
    if len(units)!=len(source) or len(metrics)!=len(source):
        raise ValueError("Compression unit count changed")
    for old,new,metric in zip(source,units,metrics):
        if not isinstance(new.get("prompt"),str) or not new["prompt"].strip():
            raise ValueError("Empty compressed prompt")
        after_bytes += len(new["prompt"].encode("utf-8"))
        before,after = metric["before"],metric["after"]
        if metric["unit_id"] != old["unit_id"] or not (type(before) is int and type(after) is int and before>=after>=0):
            raise ValueError("Invalid token metric")
        if new["prompt"] != old["prompt"] and not (after<before and metric.get("status")=="compressed"):
            raise ValueError("Unverified prompt edit")
        old["prompt"] = new["prompt"]
    if compressed != expected:
        raise ValueError("Protected compression packet metadata changed")
    # Fast18 returns updated compression_units but leaves the duplicate
    # routing_groups alias untouched. Synchronize it for a future router.
    routed = deepcopy(compressed)
    routed["routing_groups"] = deepcopy(units)
    files = response.get("files",[])
    if len(files)!=len(attachments):
        raise ValueError("Attachment count changed")
    attachment_results = []
    for index,(item,original) in enumerate(zip(files,attachments),1):
        if item.get("source_id")!=f"S{index}" or item.get("filename")!=original["filename"] or item.get("status") not in {"completed","fallback_original"}:
            raise ValueError("Attachment identity or status changed")
        file_metrics = deepcopy(item.get("metrics") or {})
        if type(original.get("size_bytes")) is int and original["size_bytes"] > 0:
            file_metrics.setdefault("original_file_bytes", original["size_bytes"])
        attachment_results.append({"attachment_id":original["attachment_id"],"filename":original["filename"],
             "status":item["status"],"job_id":item.get("job_id"),"record_id":item.get("record_id"),
             "metrics":file_metrics})
    before=sum(m["before"] for m in metrics)
    after=sum(m["after"] for m in metrics)
    return {"compressed_prompt":"\n\n".join(u["prompt"] for u in units),
            "compressed_packet":routed, "compression_record_id":result.get("record_id"),
            "attachment_results":attachment_results, "attachment_payloads":files,
            "compression_metrics":{"before":before,"after":after,"saved":before-after,
                "bytes_before":before_bytes,"bytes_after":after_bytes,
                "byte_scope":"UTF-8 task prompt content only",
                "reduction_percent":round(100*(before-after)/before,2) if before else 0,
                "tokenizer":"cl100k_base","scope":"prompt units only; excludes metadata and attachment content",
                "units":metrics}}
