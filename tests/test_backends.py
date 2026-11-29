import unittest

from nexus import (
    TARGET_BACKENDS,
    VLARegistry,
    adapter_slots,
    summary,
    supports,
    vla_slots,
    wam_slots,
)


EXPECTED_STATUS = {
    "lingbot-vla": "slot",
    "openvla": "slot",
    "pi0": "slot",
    "gr00t": "slot",
    "openwam": "slot",
    "fast-wam": "slot",
    "cosmos3": "slot",
    "lawam": "slot",
    "long-wam": "slot",
    "rlinf": "planned",
    "lerobot": "planned",
    "isaaclab": "planned",
}


class BackendCatalogueTests(unittest.TestCase):
    def test_all_target_backends_are_declared(self):
        self.assertEqual(set(TARGET_BACKENDS), set(EXPECTED_STATUS))
        self.assertEqual(summary(), EXPECTED_STATUS)

    def test_registry_slots_match_catalogue(self):
        registry = VLARegistry()
        self.assertEqual(set(vla_slots()), {"lingbot-vla", "openvla", "pi0", "gr00t"})
        self.assertEqual(set(registry.list()), set(vla_slots()))
        for name in vla_slots():
            self.assertTrue(registry.is_slot(name))

    def test_capabilities_and_programs_are_machine_readable(self):
        self.assertEqual(
            set(wam_slots()), {"openwam", "fast-wam", "cosmos3", "lawam", "long-wam"}
        )
        self.assertEqual(
            set(adapter_slots()), set(vla_slots()) | set(wam_slots())
        )
        self.assertIn("openwam", supports("world-action-model"))
        self.assertIn("pi0", supports("rtc"))
        self.assertIn("video_then_action", TARGET_BACKENDS["openwam"].programs)


if __name__ == "__main__":
    unittest.main()
