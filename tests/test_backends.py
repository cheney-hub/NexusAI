import unittest

from nexus import TARGET_BACKENDS, VLARegistry, summary, vla_slots


class BackendCatalogueTests(unittest.TestCase):
    def test_all_target_backends_are_declared(self):
        self.assertEqual(
            set(TARGET_BACKENDS),
            {
                "lingbot-vla",
                "openvla",
                "pi0",
                "gr00t",
                "rlinf",
                "lerobot",
                "isaaclab",
            },
        )
        self.assertEqual(
            summary(),
            {
                "lingbot-vla": "slot",
                "openvla": "slot",
                "pi0": "slot",
                "gr00t": "slot",
                "rlinf": "planned",
                "lerobot": "planned",
                "isaaclab": "planned",
            },
        )

    def test_registry_slots_match_catalogue(self):
        registry = VLARegistry()
        self.assertEqual(set(vla_slots()), {"lingbot-vla", "openvla", "pi0", "gr00t"})
        self.assertEqual(set(registry.list()), set(vla_slots()))
        for name in vla_slots():
            self.assertTrue(registry.is_slot(name))
