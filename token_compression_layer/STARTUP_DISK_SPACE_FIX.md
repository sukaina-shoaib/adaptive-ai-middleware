# Windows startup and disk-space fix

The launcher now runs pip with `--no-cache-dir` and only when imports are missing. It does not force-reinstall PyMuPDF every startup, and it uses in-place error handling instead of `goto :error`. It tries installed Python 3.12 and 3.11 before newer versions; it can reuse an existing environment if available.

## If you received `[Errno 28] No space left on device`

1. Close Askly.
2. Check free space on both the project drive and the system drive (Windows may also store temporary files and pip caches on C:).
3. Open a new PowerShell window and run:

   ```powershell
   py -3.14 -m pip cache purge
   ```

   If that Python version does not exist, use `python -m pip cache purge` instead. This removes pip's downloaded package cache, not your Askly project.
4. If the old `.venv` is incomplete and no other application shares it, remove only that environment:

   ```powershell
   Remove-Item -Recurse -Force '.venv'
   ```

   This does not delete Askly code, but third-party dependencies must reinstall.
5. If G: is nearly full and C: has plenty of space, set a separate virtual environment location in the PowerShell session before running `START_WINDOWS.cmd`:

   ```powershell
   $env:ASKLY_VENV_DIR = 'C:\AsklyPythonEnv'
   .\START_WINDOWS.cmd
   ```

   Only select C: if it really has free space; otherwise choose another available drive.

If nothing has enough free space, the launcher cannot install dependencies. Free storage before trying again. Do not erase unrelated files just to make this work.

## Details

- The `word_punctuation_estimate` token-count caveat and all existing compression APIs remain unchanged.
- OCR remains optional; no large AI models are installed by this startup script.
- To run later: open a terminal in the project folder and execute `.\START_WINDOWS.cmd`.
