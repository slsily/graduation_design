"""Live regression inputs must follow the active checkout, not provenance paths."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import s1_support


class CheckoutPaths(unittest.TestCase):
    def test_live_sources_follow_a_relocated_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {
                'net': 'frea/gym_carla/net.py',
                'base_policy': 'frea/scenario/scenario_policy/base_policy.py',
                'baseline_ppo': 'frea/scenario/scenario_policy/rl/ppo.py',
                'baseline_fppo': 'frea/scenario/scenario_policy/rl/fppo_adv.py',
            }
            for key, relative in sources.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# relocated ' + key, encoding='utf-8')
            with patch.object(s1_support, 'ROOT', root):
                for key in sources:
                    with self.subTest(key=key):
                        self.assertEqual(s1_support.source(key, current=True), '# relocated ' + key)


if __name__ == '__main__':
    unittest.main()
