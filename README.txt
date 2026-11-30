langchain-relevan, Day 1 step 1

1. Extract this zip to your home folder.
2. In PowerShell:
     cd $HOME\langchain-relevan
     powershell -ExecutionPolicy Bypass -File .\setup.ps1
3. Run the probe (1 real search, size 3):
     .\.venv\Scripts\python.exe probe_search.py
   If your index name does not contain "wands", pass it:
     .\.venv\Scripts\python.exe probe_search.py your-index-name

The probe never prints your API key.
