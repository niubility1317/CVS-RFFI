import subprocess,sys
for p in sys.argv[1:]:
    result=subprocess.run([sys.executable,'-u',p],creationflags=subprocess.CREATE_NO_WINDOW,check=False)
    if result.returncode:
        sys.exit(result.returncode)
