"""Launch the pinned SynthSeg CLI under current NumPy without modifying upstream."""
import runpy
import numpy as np

# Restore legacy scalar aliases inside this isolated child interpreter only.
np.int, np.float, np.bool, np.object = int, float, bool, object
# Execute the pinned upstream entry point with the arguments supplied by the caller.
runpy.run_path('.synthseg/scripts/commands/SynthSeg_predict.py', run_name='__main__')
