from pathlib import Path
import subprocess
r=Path(__file__).parent
s=subprocess.check_output(['git','show','7669a6de973959290089a04293cc542db26e5fe1:code/leo_practical/residual.py'],cwd=r).decode()
s=s.replace('from .','from leo_practical.')
assert 'input_power = float(np.mean(abs(x)**2))' in s and 'rms = float(np.sqrt(np.mean(abs(y)**2)))' in s
s=s.replace('        n = len(x)','''        if len(x)!=256 or cfg.fractional_delay_half_length!=24 or cfg.equalization_enabled:
            raise ValueError("Expected 256 samples, 24 latency and no equalizer")
        x = np.pad(x,(0,24))
        n = len(x)''').replace('input_power = float(np.mean(abs(x)**2))','input_power = float(np.mean(abs(x[:256])**2))').replace('rms = float(np.sqrt(np.mean(abs(y)**2)))','rms = float(np.sqrt(np.mean(abs(y[:256])**2)))')
(r/'tail.py').write_text(s,encoding='utf8')

