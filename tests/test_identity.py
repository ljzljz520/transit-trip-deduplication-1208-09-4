import unittest

from roadnet.identity import DedupIndex, split_by_region
from roadnet.model import RawEvent
from roadnet.network import RoadNetwork, Trip
from roadnet.query import trip_training_detail
from roadnet.scenario import build_equivalence_tape


def ev(raw_id="R1", region="P0", **over) -> RawEvent:
    base = dict(
        raw_id=raw_id, line_id="L1", train_no="G101", depart_time="08:00",
        station_id="S01", stop_index=0, kind="board", passengers=40,
        region=region, push_seq=1, service_day="2026-12-10", event_uid="U1",
    )
    base.update(over)
    return RawEvent(**base)


class IdentityTests(unittest.TestCase):
    def test_envelope_fields_do_not_change_business_key(self):
        a = ev(raw_id="RAW-A", region="P0", push_seq=1)
        b = ev(raw_id="RAW-B", region="P1", push_seq=99, received_at="later")
        self.assertEqual(a.business_key(), b.business_key())
        self.assertEqual(a.trip_key(), b.trip_key())

    def test_exact_resend_collapses_and_keeps_copies(self):
        idx = DedupIndex()
        s1, created1 = idx.observe(ev("R1", "P0"), 1)
        s2, created2 = idx.observe(ev("R2", "P1"), 2)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(len(idx), 1)
        self.assertEqual(idx.duplicate_hits, 1)
        self.assertEqual(len(s1.copies), 2)
        self.assertEqual({c.region for c in s1.copies}, {"P0", "P1"})

    def test_distinct_passengers_or_stops_are_not_merged(self):
        idx = DedupIndex()
        idx.observe(ev(event_uid="U1", passengers=40))
        idx.observe(ev(event_uid="U2", passengers=41))
        idx.observe(ev(event_uid="U1", station_id="S02", stop_index=1, kind="alight"))
        self.assertEqual(len(idx), 3)

    def test_merge_partitions_detects_cross_region_resend(self):
        p0 = DedupIndex()
        p1 = DedupIndex()
        p0.observe(ev("A1", "P0", event_uid="U1"))
        p0.observe(ev("A2", "P0", event_uid="U2"))
        p1.observe(ev(raw_id="RX1", region="P1", event_uid="U1"))  # 跨区重发 U1
        p1.observe(ev(raw_id="B2", region="P1", event_uid="U3"))
        stats = p0.merge_from(p1)
        self.assertEqual(stats["merged_cross_duplicates"], 1)
        self.assertEqual(stats["added"], 1)
        self.assertEqual(len(p0), 3)

    def test_split_by_region_preserves_order(self):
        recs = [ev(raw_id=str(i), region="P0" if i % 2 == 0 else "P1") for i in range(6)]
        streams = split_by_region(recs)
        self.assertEqual([r.raw_id for r in streams["P0"]], ["0", "2", "4"])
        self.assertEqual([r.raw_id for r in streams["P1"]], ["1", "3", "5"])

    def test_two_parallel_real_trains_and_extra_are_separate(self):
        tape = build_equivalence_tape()
        net = tape.make_network()
        from roadnet.ledger import EventLedger

        ledger = EventLedger(net)
        ledger.ingest(tape.mixed_records)

        g101 = net.find_trips("G101", "08:00")
        g103 = net.find_trips("G103", "08:14")
        g9991 = net.find_trips("G9991", "09:30")
        self.assertEqual(len(g101), 1)
        self.assertEqual(len(g103), 1)
        self.assertEqual(len(g9991), 1)
        self.assertNotEqual(g101[0].trip_id, g103[0].trip_id)
        self.assertEqual(g101[0].edge_ids, [
            "L1|S01>S02", "L1|S02>S03", "L1|S03>S04", "L1|S04>S05", "L1|S05>S06"])
        self.assertEqual(g9991[0].status, "extra")
        self.assertEqual(g9991[0].capacity, 480)
        self.assertEqual(net.capacity_total(), 560 + 560 + 480)

        d1 = trip_training_detail(net, ledger.samples(), "G101", "08:00")
        d3 = trip_training_detail(net, ledger.samples(), "G103", "08:14")
        dx = trip_training_detail(net, ledger.samples(), "G9991", "09:30")
        self.assertEqual(d1["match_count"], 1)
        self.assertEqual(d3["match_count"], 1)
        self.assertEqual(dx["match_count"], 1)
        self.assertTrue(all(e["contributor_count"] > 0 for e in d1["trips"][0]["edges"]))
        self.assertTrue(all(e["contributor_count"] > 0 for e in d3["trips"][0]["edges"]))
        # G101 的某条边能追溯到跨区重送副本
        all_copies = [c for t in d1["trips"] for e in t["edges"] for c in e["contributors"]
                      for cp in c["copies"]]
        self.assertGreaterEqual(len(all_copies), 10)

    def test_same_train_number_different_time_listed_separately(self):
        net = RoadNetwork()
        net.register_trip(Trip("L1", "G100", "08:00", ["A", "B"], service_day="d"))
        net.register_trip(Trip("L1", "G100", "09:00", ["A", "B"], service_day="d"))
        self.assertEqual(len(net.find_trips("G100")), 2)
        self.assertEqual(len(net.find_trips("G100", "08:00")), 1)


if __name__ == "__main__":
    unittest.main()
