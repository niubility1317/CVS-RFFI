import subprocess,sys
subprocess.run([sys.executable,'-u','-c','import runpy,sys; sys.path.insert(0,sys.argv[1]); sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0],run_name='__main__')',*sys.argv[1:]],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
