"""Local ASGI load test with simulated inference; not a GPU benchmark."""
import json, time, statistics
from concurrent.futures import ThreadPoolExecutor
from tests.test_quality import QualityTests
from fastapi.testclient import TestClient

def main():
    test=QualityTests(); test.setUp()
    results=[]
    try:
        def request(i):
            start=time.perf_counter()
            with TestClient(test.client.app) as client:
                r=client.post('/v1/engineer',headers=test.headers,json={'prompt':f'Explain caching {i}'})
            return time.perf_counter()-start,r.status_code==200 and r.json()['action']=='ready'
        for name,workers,count in [('smoke',1,10),('load',8,100),('stress_probe',32,200),('spike',48,96),('recovery',1,10)]:
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool: rows=list(pool.map(request,range(count)))
            elapsed=time.perf_counter()-start; times=sorted(x[0] for x in rows)
            results.append(dict(stage=name,workers=workers,requests=count,success=sum(x[1] for x in rows),seconds=round(elapsed,3),p95_ms=round(times[int(.95*(count-1))]*1000,2),mean_ms=round(statistics.mean(times)*1000,2)))
        print(json.dumps(results,indent=2))
    finally: test.doCleanups()
if __name__=='__main__': main()
