import json
import os
import sqlite3
import tempfile
import time
import unittest

from kalshi_bot.datadir import migrate


def make_setup(folder, key_id, n_trades, with_key=True, age=0):
    os.makedirs(folder, exist_ok=True)
    key = os.path.join(folder, "kalshi_private_key.pem")
    if with_key:
        with open(key, "w") as f:
            f.write(f"-----BEGIN PRIVATE KEY-----\n{key_id}\n-----END PRIVATE KEY-----\n")
    with open(os.path.join(folder, "settings.json"), "w") as f:
        json.dump({"key_id": key_id, "key_path": key, "mode": "real", "coins": ["KXBTC15M"]}, f)
    t = time.time() - age
    os.utime(os.path.join(folder, "settings.json"), (t, t))
    db = sqlite3.connect(os.path.join(folder, "bot.db"))
    db.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO trades DEFAULT VALUES", [()] * n_trades)
    db.commit()
    db.close()


class Migration(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.dest = os.path.join(self.root, "data")
        os.makedirs(self.dest)
        self.downloads = os.path.join(self.root, "Downloads")
        self.newdir = os.path.join(self.root, "NewFolder")

    def test_copies_latest_settings_key_and_biggest_history(self):
        make_setup(self.downloads, "old-key-id", n_trades=40, age=3600)   # original setup, lots of bets
        make_setup(self.newdir, "new-key-id", n_trades=2, age=0)          # re-imported key yesterday
        copied = migrate(self.dest, [self.downloads, self.newdir])
        s = json.load(open(os.path.join(self.dest, "settings.json")))
        self.assertEqual(s["key_id"], "new-key-id")                       # newest settings win
        self.assertEqual(s["key_path"], os.path.join(self.dest, "kalshi_private_key.pem"))
        self.assertIn("new-key-id", open(s["key_path"]).read())           # with their own key
        db = sqlite3.connect(os.path.join(self.dest, "bot.db"))
        self.assertEqual(db.execute("SELECT COUNT(*) FROM trades").fetchone()[0], 40)
        db.close()
        self.assertIn("API key", copied)
        # originals untouched
        self.assertTrue(os.path.exists(os.path.join(self.downloads, "kalshi_private_key.pem")))
        self.assertTrue(os.path.exists(os.path.join(self.newdir, "settings.json")))

    def test_runs_only_once(self):
        make_setup(self.downloads, "a", 1)
        self.assertTrue(migrate(self.dest, [self.downloads]))
        make_setup(self.newdir, "b", 5)
        self.assertEqual(migrate(self.dest, [self.downloads, self.newdir]), [])
        self.assertEqual(json.load(open(os.path.join(self.dest, "settings.json")))["key_id"], "a")

    def test_missing_key_file_asks_for_import_again(self):
        make_setup(self.downloads, "a", 1, with_key=False)
        migrate(self.dest, [self.downloads])
        self.assertEqual(json.load(open(os.path.join(self.dest, "settings.json")))["key_path"], "")

    def test_nothing_to_migrate(self):
        self.assertEqual(migrate(self.dest, [self.downloads]), [])
        self.assertFalse(os.path.exists(os.path.join(self.dest, "settings.json")))


if __name__ == "__main__":
    unittest.main()
