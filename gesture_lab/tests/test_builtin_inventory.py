import unittest
from robot_bridge import verify_builtin_inventory, BUILTIN_CRANE_PRESETS


class InventoryTests(unittest.TestCase):
    def rows(self):
        return [{'id':i,'name':name} for i,name in BUILTIN_CRANE_PRESETS.items()]

    def test_all_seven_and_release_required(self):
        self.assertEqual(len(verify_builtin_inventory([self.rows(),[]])),8)
        for missing in BUILTIN_CRANE_PRESETS:
            with self.subTest(missing=missing),self.assertRaises(ValueError):
                verify_builtin_inventory([[r for r in self.rows() if r['id']!=missing],[]])

    def test_wrong_names_and_duplicate_ids_rejected(self):
        rows=self.rows(); rows[0]['name']='different_action'
        with self.assertRaises(ValueError):verify_builtin_inventory([rows,[]])
        rows=self.rows();rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):verify_builtin_inventory([rows,[]])


if __name__=='__main__':unittest.main()
