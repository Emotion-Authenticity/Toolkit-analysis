# Verify FRE adapter changes without changing the inherited tests.
import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fre_replication import corrected_labels,ALIASES


class FREAdapterChecks(unittest.TestCase):
    def test_label_aliases(self):
        self.assertEqual(ALIASES['Scary (1)'],'fear')
        self.assertEqual(ALIASES['Scary (2)'],'fear')
        self.assertEqual(ALIASES['Surprised'],'surprise')
        self.assertEqual(ALIASES['Angry'],'anger')

    def test_reversal_requires_significance(self):
        base=dict(rank_biserial_r_whole=.6,rank_biserial_r_final_half=-.2,
            rank_biserial_r_final_third=.1,BH_q_whole=.01,BH_q_final_half=.3,
            BH_q_final_third=.5,robustness_original='Reversed')
        self.assertEqual(corrected_labels(pd.DataFrame([base])),['Sign change, not significant'])
        base['BH_q_final_half']=.01
        self.assertEqual(corrected_labels(pd.DataFrame([base])),['Reversed'])


if __name__=='__main__':unittest.main()
