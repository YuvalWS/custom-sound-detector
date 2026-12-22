"""Tests that need neither the YAMNet model nor a network: synthetic audio and a fake embedder."""

import base64
import json
import threading
import urllib.request

import numpy as np
import pytest

from sounddetector import SAMPLE_RATE, config
from sounddetector.app import Ring
from sounddetector.classifier import TargetModel, load_targets
from sounddetector.events import Segmenter, segment
from sounddetector.store import ClipStore

RNG = np.random.default_rng(0)


def noise(seconds, level=30):
    return (RNG.normal(0, level, int(seconds * SAMPLE_RATE))).astype(np.int16)


def knock(audio, at, amp=4000, freq=600):
    """Add a decaying low thud at `at` seconds."""
    n = int(0.08 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    thud = amp * np.exp(-t * 60) * np.sin(2 * np.pi * freq * t)
    i = int(at * SAMPLE_RATE)
    audio[i:i + n] = np.clip(audio[i:i + n] + thud, -32768, 32767).astype(np.int16)
    return audio


def chime(audio, at, seconds=0.6, amp=6000, freq=3500):
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    i = int(at * SAMPLE_RATE)
    audio[i:i + n] = np.clip(audio[i:i + n] + amp * np.sin(2 * np.pi * freq * t), -32768, 32767).astype(np.int16)
    return audio


class FakeYamNet:
    """Stands in for YAMNet: the 'embedding' is the share of energy in a few bands, plus noise."""

    sha256 = "f" * 64
    labels = [f"class_{i}" for i in range(521)]

    def windows(self, samples, hop=0.1):
        from sounddetector.events import rms_dbfs
        from sounddetector.yamnet import WINDOW

        step = int(hop * SAMPLE_RATE)
        starts = list(range(0, max(1, len(samples) - WINDOW + 1), step))
        embs, levels = [], []
        for s in starts:
            x = samples[s:s + WINDOW].astype(np.float64)
            spec = np.abs(np.fft.rfft(x, 2048)) ** 2
            bands = np.array([spec[a:b].sum() for a, b in [(0, 128), (128, 256), (256, 512), (512, 1025)]])
            emb = np.zeros(1024, dtype=np.float32)
            emb[:4] = bands / (bands.sum() + 1e-9)
            emb[4:] = RNG.normal(0, 0.01, 1020)
            embs.append(emb)
            levels.append(rms_dbfs(x))
        n = len(starts)
        return (np.stack(embs), np.zeros((n, 521), np.float32), np.array(levels, np.float32),
                np.array(starts, np.float32) / SAMPLE_RATE)

    def top_labels(self, scores, k=3):
        return []


def test_segmenter_finds_separate_events():
    audio = noise(12)
    knock(audio, 3.0)
    knock(audio, 3.3)
    chime(audio, 8.0)
    events = segment(audio, config.DEFAULTS["collection"])
    assert len(events) == 2
    first, second = events
    assert abs(first.onset / SAMPLE_RATE - 3.0) < 0.1
    assert abs(second.onset / SAMPLE_RATE - 8.0) < 0.1
    assert all((e.end - e.start) / SAMPLE_RATE >= 2.0 for e in events)  # min_clip
    assert first.peak_dbfs > first.background_dbfs + 15


def test_segmenter_ignores_quiet_sounds():
    audio = noise(6)
    knock(audio, 3.0, amp=40)
    assert segment(audio, config.DEFAULTS["collection"]) == []


def test_segmenter_caps_long_events():
    audio = noise(14)
    chime(audio, 2.0, seconds=10)
    events = segment(audio, config.DEFAULTS["collection"])
    assert events and max(e.end - e.start for e in events) <= 6 * SAMPLE_RATE


def test_streaming_matches_offline():
    audio = noise(8)
    knock(audio, 4.0)
    seg = Segmenter.from_config(config.DEFAULTS["collection"])
    events = []
    for i in range(0, len(audio), 1234):  # odd chunk sizes
        events += seg.feed(audio[i:i + 1234])
    assert [e.onset for e in events] == [e.onset for e in segment(audio, config.DEFAULTS["collection"])]


def test_ring_wraps():
    ring = Ring(1)
    data = np.arange(40000, dtype=np.int16)
    for i in range(0, len(data), 3000):
        ring.append(data[i:i + 3000])
    assert np.array_equal(ring.get(ring.pos - 100, ring.pos), data[-100:])


def test_store_labels_and_categories(tmp_path):
    store = ClipStore(tmp_path)
    clip = store.save(noise(2), {"source": "door"})
    assert store.get(clip["id"])["label"] is None
    store.set_label(clip["id"], "stroller")
    assert "stroller" in store.categories()
    with pytest.raises(ValueError):
        store.set_label(clip["id"], "../evil")
    reopened = ClipStore(tmp_path)
    assert reopened.get(clip["id"])["label"] == "stroller"
    assert reopened.stats()["labels"] == {"stroller": 1}


def test_store_rate_limit_and_prune_keep_labels(tmp_path):
    store = ClipStore(tmp_path, max_clips_per_hour=3, max_disk_mb=0)
    saved = [store.save(noise(2), {"source": "door"}) for _ in range(5)]
    assert sum(s is not None for s in saved) == 3 and store.dropped == 2
    labeled = saved[0]["id"]
    store.set_label(labeled, "knock")
    store.max_disk_mb = 0.07  # about one 2 s clip
    store.prune()
    assert labeled in {c["id"] for c in store.all()}
    assert len(store.all()) < 3


def _labeled_dataset(store):
    for i in range(8):
        a = knock(knock(noise(3), 1.0), 1.3 + 0.05 * i)
        store.set_label(store.save(a, {"source": "door"}, enforce_rate=False)["id"], "knock")
    for i in range(6):
        a = chime(noise(3), 1.0, freq=3000 + 100 * i)
        store.set_label(store.save(a, {"source": "door"}, enforce_rate=False)["id"], "doorbell_chime")
    for i in range(6):
        a = chime(noise(3), 1.0, freq=1800 + 50 * i, amp=3000)
        store.set_label(store.save(a, {"source": "door"}, enforce_rate=False)["id"], "not_knock")
    store.set_label(store.save(noise(3), {"source": "door"}, enforce_rate=False)["id"], "unsure")


def test_training_report_and_model(tmp_path):
    from sounddetector.train import NotEnoughData, train

    store = ClipStore(tmp_path)
    with pytest.raises(NotEnoughData):
        train(store, FakeYamNet(), "knock", tmp_path)
    _labeled_dataset(store)
    report = train(store, FakeYamNet(), "knock", tmp_path)
    assert report["clips"] == 20  # unsure left out
    # No full day of listening counted yet: no labeled everyday sound may alarm.
    rule = report["threshold_rule"]
    assert rule["events_per_day"] is None and rule["allowed_among_them"] == 0
    top_negative = max(c["score"] for c in report["clip_scores"] if c["label"] != "knock")
    assert report["threshold"] > top_negative or report["threshold"] == 0.99
    labels = {row["label"] for row in report["categories"]}
    assert labels == {"knock", "doorbell_chime", "not_knock"}
    # Training tried each sustain length and kept one; the model carries it to the detector.
    from sounddetector.features import SUSTAIN_OPTIONS

    assert [o["sustain"] for o in report["sustain_options"]] == list(SUSTAIN_OPTIONS)
    assert report["sustain"] in SUSTAIN_OPTIONS
    # Each sustain lists what other thresholds would find, for an override chosen by hand.
    grid = report["sustain_options"][0]["grid"]
    assert [g["threshold"] for g in grid] == sorted(g["threshold"] for g in grid)
    pairs = zip(grid, grid[1:], strict=False)
    assert all(a["found"] >= b["found"] and a["false_alarms"] >= b["false_alarms"] for a, b in pairs)
    # When no sustain fits the budget, the one with the fewest false alarms is kept.
    chosen = next(o for o in report["sustain_options"] if o["sustain"] == report["sustain"])
    if not rule["met"]:
        assert chosen["false_alarms"] == min(o["false_alarms"] for o in report["sustain_options"])
    models = load_targets(tmp_path, ["knock"], FakeYamNet.sha256)
    assert set(models) == {"knock"}
    # A model trained on other features is refused.
    assert load_targets(tmp_path, ["knock"], "0" * 64) == {}
    # Each model lists its training set, with the labels the clips had then.
    data = json.loads((tmp_path / "models" / "knock.json").read_text())
    assert data["sustain"] == report["sustain"]
    assert len(data["training_set"]) == 20 and {lab for _, lab in data["training_set"]} == {
        "knock", "doorbell_chime", "not_knock"}
    # Retraining keeps the previous model and its report.
    train(store, FakeYamNet(), "knock", tmp_path)
    history = tmp_path / "models" / "history"
    assert len(list(history.glob("knock-*.report.json"))) == 1
    assert len([p for p in history.glob("knock-*.json") if not p.name.endswith(".report.json")]) == 1
    assert (tmp_path / "reports" / "knock.json").exists()


def test_training_on_quieter_copies(tmp_path):
    from sounddetector.train import train

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    report = train(store, FakeYamNet(), "knock", tmp_path, quieter_db=[-8, -16], min_dbfs=-120)
    assert report["quieter_copies_db"] == [-8, -16]
    # The copies are cached next to each clip, so the next training is quick.
    assert len(list(tmp_path.rglob("*.aug*.npz"))) == 20
    # The "maybe" threshold is never above the alarm threshold, and the model carries both.
    maybe = report["maybe"]
    assert maybe["threshold"] <= report["threshold"] and maybe["found"] >= report["cv"]["true_positives"]
    # The "maybe" budget comes on top of the alarm budget, so it can't end up the stricter one.
    assert maybe["rule"]["budget_per_week"] == report["threshold_rule"]["budget_per_week"] + 7.0
    model = load_targets(tmp_path, ["knock"], FakeYamNet.sha256)["knock"]
    assert model.maybe_threshold == maybe["threshold"]
    # Copies too quiet for the collection gate are not learned from.
    from sounddetector.features import audible, quieter_copies

    clip = store.all()[0]["id"]
    copies = quieter_copies(store, FakeYamNet(), clip, [-8, -16], [])
    assert len(copies) == 2 and copies[0]["peak"] - copies[1]["peak"] == pytest.approx(8, abs=0.5)
    assert audible(copies, copies[0]["peak"] - 1) == copies[:1]


def test_each_saved_clip_is_published_with_its_score():
    from sounddetector.app import App

    class Pub:
        def __init__(self):
            self.sent = []

        def publish_clip(self, target, info):
            self.sent.append((target, info))

    class Model:
        threshold, maybe_threshold, check = 0.9, 0.4, None

    app = object.__new__(App)
    app.models, app.publisher = {"knock": Model()}, Pub()
    clip = {"id": "door-20261112-120000-000", "scores": {"knock": 0.55}, "recorded_at": "2026-11-12T12:00:00+02:00",
            "duration": 3.0, "peak_dbfs": -35.0, "suggested_spans": {"knock": [0.7, 1.5]}}
    app._publish_clip([clip], {})
    (target, info), = app.publisher.sent
    assert target == "knock" and info["score"] == 0.55 and not info["detected"]
    assert info["clip_ids"] == ["door-20261112-120000-000"] and info["duration"] == 3.0
    assert (info["threshold"], info["maybe_threshold"], info["span"]) == (0.9, 0.4, [0.7, 1.5])
    assert info["audio"] == "api/clips/door-20261112-120000-000/audio"


def test_score_sensor_is_an_event_log_not_a_statistic():
    from sounddetector.mqtt import Publisher

    class Client:
        def __init__(self):
            self.sent = {}

        def publish(self, topic, payload, retain=False):
            self.sent[topic] = payload

    pub = object.__new__(Publisher)
    pub.cfg = {"discovery": True, "discovery_prefix": "homeassistant", "topic_prefix": "sound_detector"}
    pub.source, pub.version, pub.client = "door", "0", Client()
    pub.base, pub.availability = "sound_detector/door", "sound_detector/door/availability"
    pub._discovery("knock")
    score = json.loads(pub.client.sent["homeassistant/sensor/sound_detector_door_knock_score/config"])
    # A state class makes Home Assistant compile 5-minute statistics for the sensor and hide it from the logbook.
    assert "state_class" not in score and "unit_of_measurement" not in score
    assert score["force_update"] is True


def test_binary_state_is_retained_so_home_assistant_has_one_after_its_restart():
    from sounddetector.mqtt import Publisher

    class Client:
        def __init__(self):
            self.sent = []

        def publish(self, topic, payload, retain=False):
            self.sent.append((topic, payload, retain))

    pub = object.__new__(Publisher)
    pub.base, pub.client = "sound_detector/door", Client()
    pub.publish_state("knock", True, {"score": 1.0})
    pub.publish_state("knock", False)
    states = [(p, r) for t, p, r in pub.client.sent if t == "sound_detector/door/knock"]
    assert states == [("ON", True), ("OFF", True)]


def test_label_suggestions(tmp_path):
    from sounddetector.app import model_outputs
    from sounddetector.features import clip_features
    from sounddetector.suggest import Suggester, report_file, train_suggester

    store = ClipStore(tmp_path)
    assert train_suggester(store, FakeYamNet(), tmp_path) is None  # nothing labeled yet
    _labeled_dataset(store)
    report = train_suggester(store, FakeYamNet(), tmp_path)
    assert set(report["classes"]) == {"knock", "doorbell_chime", "not_knock"}
    assert report["top1"] is not None and 0 <= report["top1"] <= report["top3"] <= 1
    assert report_file(tmp_path).exists()
    sug = Suggester.load(tmp_path, FakeYamNet.sha256)
    assert Suggester.load(tmp_path, "0" * 64) is None  # other YAMNet file
    knock_clip = next(m for m in store.all() if m["label"] == "knock")
    feats = clip_features(store, FakeYamNet(), knock_clip["id"])
    out = model_outputs({}, feats, store.samples(knock_clip["id"]), sug)
    (best, p), *rest = out["label_suggestions"]
    assert best == "knock" and 0 < p <= 1 and len(rest) == 2
    # Two labels: still a valid ranking (a binary fit, turned into two rows).
    s2 = ClipStore(tmp_path / "two")
    for _ in range(4):
        s2.set_label(s2.save(knock(noise(3), 1.0), {"source": "d"}, enforce_rate=False)["id"], "knock")
        s2.set_label(s2.save(chime(noise(3), 1.0), {"source": "d"}, enforce_rate=False)["id"], "door")
    assert train_suggester(s2, FakeYamNet(), tmp_path / "two")["classes"] == ["door", "knock"]
    s = Suggester.load(tmp_path / "two", FakeYamNet.sha256)
    assert s.labels.probs(np.zeros((1, 1024))).sum() == pytest.approx(1)


def test_a_sure_kind_of_sound_goes_before_not_a_knock():
    from sounddetector.suggest import Suggester

    def model(classes, bias):  # a model that ignores the sound: its probabilities come from the biases
        return {"classes": classes, "mean": [0.0], "scale": [1.0], "coef": [[0.0]] * len(classes),
                "intercept": list(np.log(bias))}

    feats = {"emb": np.zeros((3, 1)), "levels": np.zeros(3)}
    s = Suggester({**model(["door", "knock", "not_knock"], [0.15, 0.05, 0.8]),
                   "kinds": model(["door", "voice"], [0.9, 0.1])})
    assert [c for c, _ in s.suggest(feats)] == ["door", "not_knock", "knock"]
    assert s.suggest(feats)[0][1] == 0.9  # the kinds model's probability
    unsure = Suggester({**model(["door", "knock", "not_knock"], [0.15, 0.05, 0.8]),
                        "kinds": model(["beep", "door", "voice"], [0.25, 0.4, 0.35])})
    assert [c for c, _ in unsure.suggest(feats)] == ["not_knock", "door", "knock"]
    knocky = Suggester({**model(["door", "knock", "not_knock"], [0.1, 0.7, 0.2]),
                        "kinds": model(["door", "voice"], [0.9, 0.1])})
    assert [c for c, _ in knocky.suggest(feats)] == ["knock", "door", "not_knock"]


def test_event_counts_give_events_per_day(tmp_path):
    import time as _t

    store = ClipStore(tmp_path)
    assert store.events_per_day() is None
    for days_ago, n in ((3, 100), (2, 120), (1, 80)):
        for _ in range(n):
            store.count_event(_t.time() - days_ago * 86400)
    store.count_event()  # today does not count until it is over
    assert store.events_per_day() == 100


def test_model_roundtrip(tmp_path):
    data = {"target": "knock", "mean": [0.0] * 3, "scale": [1.0] * 3, "coef": [1.0, 0.0, 0.0],
            "intercept": 0.0, "threshold": 0.5}
    TargetModel(data).save(tmp_path / "m.json")
    m = TargetModel.load(tmp_path / "m.json")
    p = m.predict(np.array([[10.0, 0, 0], [-10.0, 0, 0]]))
    assert p[0] > 0.99 and p[1] < 0.01


def test_web_api(tmp_path):
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["web"].update({"host": "127.0.0.1", "port": 0, "password": "pw"})
    store = ClipStore(tmp_path)
    clip = store.save(noise(2), {"source": "door"})
    httpd = Server(cfg, store).serve()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    auth = {"Authorization": "Basic " + base64.b64encode(b"admin:pw").decode()}

    def call(path, data=None, headers=auth):
        req = urllib.request.Request(base + path, headers={**headers, "Content-Type": "application/json"},
                                     data=None if data is None else json.dumps(data).encode())
        with urllib.request.urlopen(req) as resp:
            return resp.read()

    with pytest.raises(urllib.error.HTTPError) as err:
        call("/api/clips", headers={})
    assert err.value.code == 401
    listed = json.loads(call("/api/clips?label=unlabeled"))
    assert listed["total"] == 1
    call(f"/api/clips/{clip['id']}/label", {"label": "knock"})
    assert json.loads(call("/api/clips?label=knock"))["total"] == 1
    assert json.loads(call(f"/api/clips?label=all&find={clip['id'][-8:].upper()}"))["total"] == 1
    assert json.loads(call("/api/clips?label=all&find=no-such-file.mp4"))["total"] == 0
    assert call(f"/api/clips/{clip['id']}/audio")[:4] == b"RIFF"
    import shutil

    if shutil.which("ffmpeg"):  # Ogg/Opus, for a Telegram voice note
        assert call(f"/api/clips/{clip['id']}/audio?format=ogg")[:4] == b"OggS"
    assert b"Sound detector" in call("/")
    # API keys: made with the password, shown once, stored hashed.
    made = json.loads(call("/api/keys", {"name": "Home Assistant", "scope": "labeling"}))
    key, full = made["key"], json.loads(call("/api/keys", {"name": "Claude", "scope": "full"}))["key"]
    assert key not in (tmp_path / "api_keys.json").read_text()
    assert [k["name"] for k in json.loads(call("/api/keys"))["keys"]] == ["Home Assistant", "Claude"]
    bearer = {"Authorization": f"Bearer {key}"}
    assert call(f"/api/clips/{clip['id']}/audio", headers=bearer)[:4] == b"RIFF"
    labeled = call(f"/api/clips/{clip['id']}/label", {"label": "knock"}, headers={"X-API-Key": key})
    assert json.loads(labeled)["label"] == "knock"
    for path, data in (("/api/settings", None), ("/api/update", {}), ("/api/keys", None)):
        with pytest.raises(urllib.error.HTTPError) as err:
            call(path, data, headers=bearer)
        assert err.value.code == 403
    assert json.loads(call("/api/settings", headers={"Authorization": f"Bearer {full}"}))
    with pytest.raises(urllib.error.HTTPError) as err:  # not even a full key manages keys
        call("/api/keys", {"name": "x", "scope": "full"}, headers={"Authorization": f"Bearer {full}"})
    assert err.value.code == 403
    call(f"/api/keys/{made['id']}/revoke", {})
    with pytest.raises(urllib.error.HTTPError) as err:
        call("/api/clips", headers=bearer)
    assert err.value.code == 401
    # Not installed by install.sh: the UI can show the version, but not update.
    sw = json.loads(call("/api/update"))
    assert sw["can_update"] is False and sw["installed"] is None
    with pytest.raises(urllib.error.HTTPError) as err:
        call("/api/update", {})
    assert err.value.code == 400 and not (tmp_path / "update-request").exists()
    store.update(clip["id"], label_suggestions=[["door", 0.8], ["voice", 0.1]])
    assert json.loads(call("/api/clips?label=all&suggested=door"))["total"] == 1
    assert json.loads(call("/api/clips?label=all&suggested=voice"))["total"] == 0
    (tmp_path / "settings.yaml").write_text("mqtt: {password: secret}")
    (tmp_path / "models" / "history").mkdir(parents=True)
    (tmp_path / "models" / "history" / "knock-old.json").write_text("{}")
    store.wav_path(clip["id"]).with_name(f"{clip['id']}.embabc.npz").write_bytes(b"x")
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(call("/api/export")), mode="r:gz") as tar:
        names = tar.getnames()
        assert json.load(tar.extractfile("backup.json"))["stats"]["labels"] == {"knock": 1}
    assert {f"clips/{store.wav_path(clip['id']).parent.name}/{clip['id']}.{x}" for x in ("wav", "json")} <= set(names)
    assert "models/history/knock-old.json" in names
    assert not any(n.endswith(".npz") or "settings" in n for n in names)
    with pytest.raises(urllib.error.HTTPError) as err:
        call("/api/clips/..%2F..%2Fetc%2Fpasswd/audio")
    assert err.value.code == 404
    httpd.shutdown()


def test_redact_hides_stream_login():
    from sounddetector.audio import redact

    msg = "rtsp://restream:s3cr%40t@10.1.2.3:8554/door: Connection refused"
    assert "s3cr" not in redact(msg) and "rtsp://***@10.1.2.3:8554/door" in redact(msg)


def test_budget_threshold():
    from sounddetector.train import budget_threshold

    neg = np.array([0.9, 0.6, 0.3] + [0.05] * 697)  # 700 labeled everyday sounds
    # 100 sounds a day = 700 a week, so 1 false alarm a week allows 1 of the 700 above.
    r = budget_threshold(neg, 100, 1.0)
    assert r["threshold"] == 0.61 and r["rule"]["above_threshold"] == 1 and r["rule"]["met"]
    assert r["rule"]["estimated_per_week"] == 1.0
    # Ten times the sounds per day: none may alarm, so just above the highest one.
    assert budget_threshold(neg, 1000, 1.0)["threshold"] == 0.91
    # Too few labeled sounds to verify: say how many are needed.
    small = budget_threshold(np.array([0.2] * 20), 100, 1.0)
    assert small["rule"]["resolution_per_week"] == 35.0 and small["rule"]["sounds_needed"] == 700
    assert small["threshold"] == 0.5  # never below the model's own decision point
    # Unknown rate: nothing labeled may alarm.
    assert budget_threshold(neg, None, 1.0)["threshold"] == 0.91


def test_stream_url_encodes_login():
    from sounddetector.config import stream_url

    src = {"url": "rtsp://host:8554/door", "username": "restream", "password": "p@ss/w:rd#1"}
    assert stream_url(src) == "rtsp://restream:p%40ss%2Fw%3Ard%231@host:8554/door"
    assert stream_url({"url": "rtsp://u:p@host/x", "username": "a"}) == "rtsp://u:p@host/x"
    assert stream_url({"url": "/tmp/file.mp4", "username": "a"}) == "/tmp/file.mp4"
    assert stream_url({"url": "rtsp://host/x"}) == "rtsp://host/x"


def test_settings_override_and_secrets(tmp_path):
    import yaml

    conf = tmp_path / "config.yaml"
    conf.write_text(yaml.safe_dump({"data_dir": str(tmp_path), "mqtt": {"host": "a", "password": "old"}}))
    cfg = config.load(conf)
    config.save_settings(cfg, {"mqtt": {"host": "b", "password": "", "port": "1884"},
                               "detection": {"targets": "knock, footsteps", "thresholds": {"knock": "0.8"}}})
    cfg2 = config.load(conf)
    assert cfg2["mqtt"]["host"] == "b" and cfg2["mqtt"]["port"] == 1884
    assert cfg2["mqtt"]["password"] == "old"  # empty secret keeps the current one
    assert cfg2["detection"]["targets"] == ["knock", "footsteps"]
    assert cfg2["detection"]["thresholds"] == {"knock": 0.8}
    view = config.editable_view(cfg2)
    assert view["mqtt"]["password"] == {"set": True}  # never the value
    config.save_settings(cfg2, {"mqtt": {"password": {"clear": True}}})
    assert config.load(conf)["mqtt"]["password"] is None
    assert (tmp_path / "settings.yaml").stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError):
        config.save_settings(cfg2, {"data_dir": {"x": 1}})
    with pytest.raises(ValueError):
        config.save_settings(cfg2, {"detection": {"targets": "../x"}})


def test_clips_saved_in_the_same_millisecond_get_usable_ids(tmp_path):
    store = ClipStore(tmp_path)
    ids = [store.save(noise(1), {"source": "door", "recorded_at": 1700000000.0}, enforce_rate=False)["id"]
           for _ in range(3)]
    assert len(set(ids)) == 3
    for clip_id in ids:
        assert store.wav_path(clip_id).exists()
        store.set_label(clip_id, "knock")


def test_stream_check_measures_a_file(tmp_path):
    from sounddetector.audio import write_wav
    from sounddetector.checks import test_stream

    audio = knock(noise(4), 2.0)
    write_wav(tmp_path / "a.wav", audio)
    r = test_stream(str(tmp_path / "a.wav"))
    assert r["ok"] and r["audio_tracks"][0]["sample_rate"] == "16000"
    assert r["loudest_dbfs"] > r["level_dbfs"]
    bad = test_stream(str(tmp_path / "missing.wav"))
    assert not bad["ok"] and bad["error"]


def test_mqtt_check_reports_an_unreachable_broker():
    from sounddetector.checks import test_mqtt

    r = test_mqtt("127.0.0.1", 1, None, None, timeout=2)
    assert not r["ok"] and "cannot reach" in r["error"]


def test_log_buffer_masks_stream_logins():
    import logging

    from sounddetector.logbuffer import BufferHandler

    h = BufferHandler()
    log = logging.getLogger("sounddetector.test")
    log.addHandler(h)
    log.warning("ffmpeg: rtsp://restream:hunter2@10.0.0.5:8554/door: 401 Unauthorized")
    line = h.since(0)[-1]
    assert "hunter2" not in line["msg"] and line["name"] == "test" and line["level"] == "WARNING"
    assert h.since(line["seq"]) == []


def test_marked_span_limits_training_windows(tmp_path):
    from sounddetector.features import span_windows, training_windows

    starts = np.arange(0, 4.4, 0.1)  # a 5.36 s clip
    sel = span_windows(starts, [3.4, 4.2])
    # Only windows that sit mostly inside the knock, none from the talking at the start.
    assert starts[sel].min() >= 2.85 and starts[sel].max() <= 3.85
    assert len(span_windows(starts, [5.3, 5.36])) == 1  # never empty
    # A louder sound outside the span no longer decides which windows are used.
    levels = np.full(len(starts), -60.0, np.float32)
    levels[:10] = -30.0
    picked = training_windows({"levels": levels, "starts": starts}, [3.4, 4.2])
    assert len(picked) and set(picked) <= set(sel)

    store = ClipStore(tmp_path)
    clip = store.save(noise(5), {"source": "door"})
    assert store.set_span(clip["id"], [4.2, 3.4])["span"] == [3.4, 4.2]
    assert store.set_span(clip["id"], [-1, 99])["span"] == [0.0, 5.0]
    with pytest.raises(ValueError):
        store.set_span(clip["id"], [1, 1.05])
    with pytest.raises(ValueError):
        store.set_span(clip["id"], "all")
    assert store.set_span(clip["id"], None)["span"] is None


def test_model_suggests_where_the_knock_is():
    from sounddetector.features import suggest_span

    audio = knock(noise(5, level=20), 3.6, amp=8000)
    starts = np.arange(0, 4.05, 0.1)
    probs = np.where((starts > 2.7) & (starts < 3.6), 0.9, 0.05)  # windows holding the knock
    span = suggest_span(probs, starts, audio)
    assert span[0] <= 3.6 <= span[1] and span[1] - span[0] < 1.0
    assert suggest_span(np.full(len(starts), 0.2), starts, audio) is None


def test_sustained_score_needs_a_run_of_windows():
    from sounddetector.features import sustained_score

    starts = np.arange(0, 3.0, 0.1)
    click = np.full(len(starts), 0.01)
    click[10:13] = 0.999  # one short sound: high in a few windows
    series = np.full(len(starts), 0.01)
    series[10:20] = [0.99, 0.97, 0.995, 0.98, 0.99, 0.999, 0.96, 0.99, 0.98, 0.97]  # a knock series
    assert sustained_score(click, starts, 0.0) == pytest.approx(0.999)
    assert sustained_score(click, starts, 0.4) == pytest.approx(0.01)
    assert sustained_score(series, starts, 0.4) == pytest.approx(0.97)
    assert sustained_score(series, starts, 0.8) == pytest.approx(0.96)
    # A clip too short for the run is scored as a whole.
    assert sustained_score(np.array([0.9, 0.95]), np.array([0.0, 0.1]), 0.4) == pytest.approx(0.9)


def test_live_detector_waits_for_the_sustain_time():
    from sounddetector.app import App, TargetState

    class Seg:
        active, last_active = True, 0

    class Yam:
        def __init__(self):
            self.p = 0.0

        def window(self, samples):
            return np.array([self.p], dtype=np.float32), None

    class Model:
        threshold = live_threshold = 0.9
        sustain, check = 0.4, None

        def predict(self, emb):
            return np.asarray(emb, dtype=np.float64)

    app = object.__new__(App)
    app.cfg = {"detection": {"hop": 0.1, "off_delay": 10.0, "min_hits": 1}}
    app.models, app.states = {"knock": Model()}, {"knock": TargetState()}
    app.ring, app.segmenter, app.yamnet = Ring(30), Seg(), Yam()
    app._since_hop, app._hits, app.publisher = 0, __import__("collections").deque(maxlen=200), None
    step = np.zeros(int(0.1 * SAMPLE_RATE), dtype=np.int16)

    def feed(p, n):
        app.yamnet.p = p
        for _ in range(n):
            app.ring.append(step)
            app._detect(len(step))

    feed(0.0, 12)
    feed(0.99, 3)  # a click: 0.2 s above the threshold
    feed(0.0, 2)
    assert not app.states["knock"].on and not app._hits
    feed(0.99, 5)  # a knock series: 0.4 s above it
    assert app.states["knock"].on and len(app._hits) == 1


def test_split_a_clip_and_undo_it(tmp_path):
    store = ClipStore(tmp_path)
    audio = knock(chime(noise(4), 0.5), 3.0)
    clip = store.save(audio, {"source": "import", "imported_from": "door.mp4", "import_offset": 10.0,
                              "detections": [{"target": "knock", "score": 0.99, "offset": 3.1}]})
    store.set_label(clip["id"], "doorbell_chime")
    a, b = store.split(clip["id"], 2.0)
    assert [p["duration"] for p in (a, b)] == [2.0, 2.0]
    assert a["label"] is None and b["label"] is None and a["split_from"] == clip["id"]
    assert (a["import_offset"], b["import_offset"]) == (10.0, 12.0)
    assert a["detections"] == [] and b["detections"][0]["offset"] == 1.1
    assert np.array_equal(np.concatenate([store.samples(a["id"]), store.samples(b["id"])]), audio)
    assert {m["id"] for m in store.all()} == {a["id"], b["id"]}
    with pytest.raises(ValueError):
        store.split(a["id"], 0.1)  # parts must be at least MIN_PART long
    # A part split again must be undone first.
    store.split(b["id"], 1.0)
    with pytest.raises(ValueError):
        store.unsplit(clip["id"])
    store.unsplit(b["id"])
    restored = store.unsplit(clip["id"])
    assert restored["label"] == "doorbell_chime"
    assert [m["id"] for m in store.all()] == [clip["id"]]
    assert np.array_equal(store.samples(clip["id"]), audio)
    # It survives a restart.
    assert [m["id"] for m in ClipStore(tmp_path).all()] == [clip["id"]]


def test_password_signs_the_browser_in_for_months(tmp_path):
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["web"].update({"host": "127.0.0.1", "port": 0, "password": "pw"})
    server = Server(cfg, ClipStore(tmp_path))
    httpd = server.serve()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    auth = {"Authorization": "Basic " + base64.b64encode(b"admin:pw").decode()}
    with urllib.request.urlopen(urllib.request.Request(base + "/api/status", headers=auth)) as resp:
        cookie = resp.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and f"Max-Age={90 * 86400}" in cookie
    token = cookie.split(";")[0]
    # The cookie alone is enough, until it expires or the password changes.
    with urllib.request.urlopen(urllib.request.Request(base + "/api/status", headers={"Cookie": token})) as resp:
        assert resp.status == 200
    value = token.split("=", 1)[1]
    forged = value[:-1] + ("1" if value[-1] == "0" else "0")  # always differs from the real signature
    for bad in ("sd_session=" + forged, "sd_session=1.abc"):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(urllib.request.Request(base + "/api/status", headers={"Cookie": bad}))
        assert err.value.code == 401
    import time as _time

    assert not server.session_valid(value, "Basic other")
    assert not server.session_valid(value, "Basic " + base64.b64encode(b"admin:pw").decode(),
                                    now=_time.time() + 91 * 86400)
    httpd.shutdown()


def test_rescore_covers_labeled_and_recent_clips(tmp_path):
    import time as _time

    from sounddetector.train import rescore_ids

    store = ClipStore(tmp_path)
    old = store.save(noise(2), {"source": "door", "recorded_at": _time.time() - 3 * 86400}, enforce_rate=False)
    old_labeled = store.save(noise(2), {"source": "door", "recorded_at": _time.time() - 3 * 86400},
                             enforce_rate=False)
    store.set_label(old_labeled["id"], "not_knock")
    new = store.save(noise(2), {"source": "door"}, enforce_rate=False)
    assert set(rescore_ids(store, "recent")) == {old_labeled["id"], new["id"]}
    assert set(rescore_ids(store, "all")) == {old["id"], old_labeled["id"], new["id"]}
    assert rescore_ids(store, "none") == []
    with pytest.raises(ValueError):
        rescore_ids(store, "everything")


def test_previous_models_can_be_listed_and_made_active(tmp_path):
    from sounddetector.classifier import activate, list_models, model_report
    from sounddetector.train import train

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    first = train(store, FakeYamNet(), "knock", tmp_path)
    import os

    os.utime(tmp_path / "models" / "knock.json", (1e9, 1e9))  # trained earlier
    second = train(store, FakeYamNet(), "knock", tmp_path, false_alarms_per_week=3.0)
    models = list_models(tmp_path, "knock")
    assert [m["active"] for m in models] == [True, False]
    old = models[1]
    assert old["has_report"] and old["cv"] == first["cv"]
    assert model_report(tmp_path, "knock", old["id"])["trained_at"] == first["trained_at"]
    with pytest.raises(ValueError):
        model_report(tmp_path, "knock", "../../etc/passwd")
    with pytest.raises(ValueError):  # trained on other features
        activate(tmp_path, "knock", old["id"], "0" * 64)
    archived = activate(tmp_path, "knock", old["id"], FakeYamNet.sha256)
    assert model_report(tmp_path, "knock")["trained_at"] == first["trained_at"]
    assert model_report(tmp_path, "knock", archived)["trained_at"] == second["trained_at"]
    assert [m["id"] for m in list_models(tmp_path, "knock")] == ["active", archived]
    with pytest.raises(KeyError):
        activate(tmp_path, "knock", old["id"], FakeYamNet.sha256)  # no longer in the history


def test_debug_collection_saves_only_likely_knocks(tmp_path):
    from sounddetector.app import App
    from sounddetector.events import Event

    class Model:
        threshold, maybe_threshold, sustain, check = 0.9, 0.4, 0.0, None

        def __init__(self, p):
            self.p = p

        def predict(self, emb):
            return np.full(len(np.atleast_2d(emb)), self.p)

    def run(mode, p, hits=(), floor=1.0):
        cfg = config.load(None)
        cfg["collection"]["mode"] = mode
        cfg["collection"]["debug_min_score"] = floor
        app = object.__new__(App)
        app.cfg, app.store, app.yamnet = cfg, ClipStore(tmp_path / f"{mode}-{p}-{len(hits)}"), FakeYamNet()
        app.models, app.publisher, app.suggester, app.events_seen = {"knock": Model(p)}, None, None, 0
        app.ring, app._hits, app.source_name = Ring(30), deque(hits), "door"
        app.ring.append(noise(4))
        app._event_done(Event(start=0, end=3 * SAMPLE_RATE, onset=SAMPLE_RATE, sound_end=2 * SAMPLE_RATE,
                              peak_dbfs=-30.0, background_dbfs=-60.0))
        return len(app.store.all())

    from collections import deque

    assert run("all", 0.0) == 1
    assert run("off", 1.0) == 0
    assert run("debug", 0.1) == 0
    assert run("debug", 0.5) == 1  # at least the "maybe" threshold
    assert run("debug", 0.0, [(int(1.5 * SAMPLE_RATE), "knock", 0.95)]) == 1  # the live detector fired
    assert run("debug", 0.3, floor=0.25) == 1  # a near-miss, saved for labeling
    assert run("debug", 0.2, floor=0.25) == 0


def test_collection_mode_comes_from_the_older_switch():
    from sounddetector.config import collection_mode

    cfg = config.load(None)
    assert collection_mode(cfg) == "all"
    cfg["collection"]["enabled"] = False
    assert collection_mode(cfg) == "debug"
    cfg["collection"]["mode"] = "off"
    assert collection_mode(cfg) == "off"


def test_select_every_matching_clip_and_delete_them(tmp_path):
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["web"].update({"host": "127.0.0.1", "port": 0, "password": None})
    store = ClipStore(tmp_path)
    ids = [store.save(noise(2), {"source": "door"}, enforce_rate=False)["id"] for _ in range(5)]
    store.set_label(ids[0], "knock")
    httpd = Server(cfg, store).serve()
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, data=None):
        req = urllib.request.Request(base + path, headers={"Content-Type": "application/json"},
                                     data=None if data is None else json.dumps(data).encode())
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())

    matching = call("/api/clips?label=unlabeled&limit=2&ids_only=1")
    assert matching["total"] == 4 and set(matching["ids"]) == set(ids[1:])  # all of them, not one page
    assert call("/api/bulk-delete", {"ids": [*matching["ids"], "no-such-clip"]})["deleted"] == 4
    assert [c["id"] for c in store.all()] == [ids[0]]
    assert not store.wav_path(ids[0]).with_name(f"{ids[1]}.wav").exists()
    httpd.shutdown()
    from sounddetector.apikeys import allowed

    assert not allowed("labeling", "POST", ["api", "bulk-delete"])


def test_one_sound_cut_by_the_clip_limit_is_one_alert(tmp_path):
    from collections import deque

    from sounddetector.apikeys import allowed
    from sounddetector.app import App
    from sounddetector.events import Event

    class Model:
        threshold, maybe_threshold, sustain, check = 0.9, 0.4, 0.0, None

        def predict(self, emb):
            return np.full(len(np.atleast_2d(emb)), 0.2)

    class Pub:
        def __init__(self):
            self.sent = []

        def publish_clip(self, target, info):
            self.sent.append((target, info))

        def publish_state(self, *a):
            pass

    cfg = config.load(None)
    cfg["collection"]["mode"] = "all"
    app = object.__new__(App)
    app.cfg, app.store, app.yamnet = cfg, ClipStore(tmp_path), FakeYamNet()
    app.models, app.publisher, app.suggester, app.events_seen = {"knock": Model()}, Pub(), None, 0
    app.states = {"knock": type("S", (), {"on": True})()}
    app._attrs = lambda target, **extra: extra
    app.ring, app.source_name = Ring(30), "door"
    app.ring.append(noise(16))
    sr = SAMPLE_RATE
    app._hits = deque([(7 * sr, "knock", 0.99)])  # the live detector fired in the second clip
    app._event_done(Event(start=0, end=6 * sr, onset=sr * 3 // 4, sound_end=6 * sr, peak_dbfs=-30.0,
                          background_dbfs=-60.0, cut=True))
    assert app.publisher.sent == []  # waits: the sound may go on
    app._event_done(Event(start=int(5.25 * sr), end=10 * sr, onset=6 * sr, sound_end=9 * sr, peak_dbfs=-25.0,
                          background_dbfs=-60.0))
    (target, info), = app.publisher.sent
    first, second = info["clip_ids"]
    assert info["clip_id"] == second and info["detected"] and info["peak_dbfs"] == -25.0
    assert info["group_audio"] == f"api/clips/{second}/group-audio"
    assert abs(info["duration"] - 10.0) < 0.05
    assert app.store.group_ids(first) == [first, second] == app.store.group_ids(second)
    assert abs(len(app.store.group_samples(first)) - 10 * sr) < sr // 50  # the 0.75 s overlap played once

    # "Not a knock" from the alert labels the whole sound; a label already set is kept.
    app.store.set_label(first, "music")
    app.store.label_group(second, "not_knock")
    assert [app.store.get(c)["label"] for c in (first, second)] == ["music", "not_knock"]
    assert allowed("labeling", "GET", ["api", "clips", second, "group-audio"])

    # A clip that ends in quiet is its own alert at once; a cut one with nothing after it, after 1 s.
    app.publisher.sent.clear()
    app._hits = deque()
    app._event_done(Event(start=11 * sr, end=14 * sr, onset=12 * sr, sound_end=13 * sr, peak_dbfs=-30.0,
                          background_dbfs=-60.0))
    assert len(app.publisher.sent) == 1 and len(app.publisher.sent[0][1]["clip_ids"]) == 1
    app._event_done(Event(start=14 * sr, end=16 * sr, onset=14 * sr, sound_end=16 * sr, peak_dbfs=-30.0,
                          background_dbfs=-60.0, cut=True))
    assert len(app.publisher.sent) == 1
    app.segmenter = type("Seg", (), {"active": False, "feed": lambda self, chunk: []})()
    app._detect, app.states = (lambda n: None), {}
    app.process(noise(1.5))
    assert len(app.publisher.sent) == 2



def test_labels_to_check_come_in_fair_test_order(tmp_path):
    from sounddetector.classifier import report_path
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    store = ClipStore(tmp_path)
    ids = [store.save(noise(2), {"source": "door"}, enforce_rate=False)["id"] for _ in range(4)]
    for i, label in zip(ids, ("knock", "knock", "knock", "footsteps"), strict=True):
        store.set_label(i, label)
    server = Server(cfg, store)
    path = report_path(tmp_path, "knock")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"clip_scores": [{"id": ids[0], "label": "knock", "score": 0.9},
                                                {"id": ids[1], "label": "knock", "score": 0.1},
                                                {"id": ids[3], "label": "footsteps", "score": 0.95}]}))
    page = server.list_clips({"label": "knock", "sort": "fair_low"})["clips"]
    # The doubtful knock first; one labeled after the training has no fair score and comes last.
    assert [c["id"] for c in page] == [ids[1], ids[0], ids[2]]
    assert page[0]["fair_score"] == 0.1 and "fair_score" not in page[2]
    page = server.list_clips({"label": "negative", "sort": "fair_high"})["clips"]
    assert [c["id"] for c in page] == [ids[3]]


def test_boosted_trees_train_save_and_score(tmp_path):
    from sounddetector.classifier import list_models, model_path
    from sounddetector.train import train

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    report = train(store, FakeYamNet(), "knock", tmp_path, model="boosted_trees")
    assert report["model"] == "boosted_trees" and report["cv"]["true_positives"] > 0
    data = json.loads(model_path(tmp_path, "knock").read_text())
    assert data["kind"] == "boosted_trees" and "coef" not in data
    model = load_targets(tmp_path, ["knock"], FakeYamNet.sha256)["knock"]
    p = model.predict(np.zeros((3, 1024), dtype=np.float32))
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()
    # A logistic model trained after it is told apart in the Models list.
    train(store, FakeYamNet(), "knock", tmp_path, model="logistic", activate="always")
    assert [m["model"] for m in list_models(tmp_path, "knock")] == ["logistic", "boosted_trees"]
    cfg = config.load(None)
    assert cfg["training"]["model"] == "boosted_trees"
    from sounddetector.train import options

    assert options(cfg)["model"] == "boosted_trees"


def _summary(recall, met=True, fa=0.5, folds=5):
    return {"cv": {"recall": recall}, "threshold_rule": {"met": met, "estimated_per_week": fa}, "folds": folds}


def test_a_new_model_replaces_the_active_one_only_if_it_is_better():
    from sounddetector.train import is_better

    active = _summary(0.80)
    assert is_better(_summary(0.85), active)[0]
    assert not is_better(_summary(0.70), active)[0]
    # A tie goes to the new model, which has seen more labels, unless it alarms more.
    assert is_better(_summary(0.80), active)[0]
    assert not is_better(_summary(0.80, fa=0.9), active)[0]
    # Finding more knocks does not excuse a blown false-alarm budget; meeting one the active misses does.
    ok, why = is_better(_summary(0.95, met=False), active)
    assert not ok and "budget" in why
    assert is_better(_summary(0.60), _summary(0.9, met=False))[0]
    # A model that could not be tested (too few clips) never replaces a tested one.
    assert not is_better(_summary(0.0, folds=1), active)[0]
    # An active model with no numbers (trained before they were kept) cannot be defended.
    assert is_better(_summary(0.1), {"cv": None})[0]


def test_a_worse_model_waits_in_the_history_until_made_active(tmp_path):
    from sounddetector.classifier import activate, list_models, model_path, model_report
    from sounddetector.train import train

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    first = train(store, FakeYamNet(), "knock", tmp_path)
    assert first["activation"]["activated"]  # the first model has nothing to be compared with
    # Pretend the active model did better in its own test than any retraining can.
    path = model_path(tmp_path, "knock")
    data = json.loads(path.read_text())
    data["summary"]["cv"]["recall"] = 2.0
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    report = train(store, FakeYamNet(), "knock", tmp_path)
    assert not report["activation"]["activated"]
    assert path.read_bytes() == before  # the detector keeps the model it had
    models = list_models(tmp_path, "knock")
    assert [m["active"] for m in models] == [True, False]
    waiting = models[1]
    assert waiting["kept_out"] and waiting["trained_at"] == report["trained_at"]
    assert model_report(tmp_path, "knock", waiting["id"])["activation"]["activated"] is False
    # "Make active" overrides the comparison, and the note about it goes away.
    activate(tmp_path, "knock", waiting["id"], FakeYamNet.sha256)
    assert model_report(tmp_path, "knock")["activation"]["activated"] is True
    assert all(m["kept_out"] is None for m in list_models(tmp_path, "knock"))
    assert json.loads(path.read_text())["trained_at"] == report["trained_at"]
    # activate="always" is for when you know better.
    data = json.loads(path.read_text())
    data["summary"]["cv"]["recall"] = 2.0
    path.write_text(json.dumps(data))
    forced = train(store, FakeYamNet(), "knock", tmp_path, activate="always")
    assert forced["activation"]["activated"]
    assert json.loads(path.read_text())["trained_at"] == forced["trained_at"]
    assert first["activation"]["reason"] == "the first model"


def test_weekly_slot_and_what_was_labeled_since_the_last_training(tmp_path):
    from datetime import datetime

    from sounddetector import autotrain
    from sounddetector.train import labeled_since_training, train

    tz = datetime.now().astimezone().tzinfo
    wed = datetime(2026, 12, 16, 15, 0, tzinfo=tz)  # a Wednesday
    assert autotrain.last_slot(wed, "sunday", 3) == datetime(2026, 12, 13, 3, 0, tzinfo=tz)
    assert autotrain.last_slot(wed, "wednesday", 3) == datetime(2026, 12, 16, 3, 0, tzinfo=tz)
    assert autotrain.last_slot(wed, "wednesday", 20) == datetime(2026, 12, 9, 20, 0, tzinfo=tz)
    assert autotrain.next_slot(wed, "sunday", 3) == datetime(2026, 12, 20, 3, 0, tzinfo=tz)
    # Due when a slot has passed since the last check; a missed week is made up once, not repeated.
    assert not autotrain.due(wed, datetime(2026, 12, 14, 9, 0, tzinfo=tz), "sunday", 3)
    assert autotrain.due(wed, datetime(2026, 12, 12, 9, 0, tzinfo=tz), "sunday", 3)
    assert autotrain.due(wed, datetime(2026, 11, 20, 9, 0, tzinfo=tz), "sunday", 3)

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    assert labeled_since_training(store, tmp_path, "knock") is None  # never trained
    train(store, FakeYamNet(), "knock", tmp_path)
    assert labeled_since_training(store, tmp_path, "knock") == 0
    new = store.save(noise(3), {"source": "door"}, enforce_rate=False)["id"]
    assert labeled_since_training(store, tmp_path, "knock") == 0  # unlabeled sounds are not new labels
    store.set_label(new, "unsure")
    assert labeled_since_training(store, tmp_path, "knock") == 0  # nor is "unsure"
    store.set_label(new, "not_knock")
    assert labeled_since_training(store, tmp_path, "knock") == 1
    first = next(m["id"] for m in store.all() if m["label"] == "knock")
    store.set_label(first, "not_knock")  # a changed label counts too
    assert labeled_since_training(store, tmp_path, "knock") == 2


def test_weekly_training_runs_when_clips_were_labeled(tmp_path):
    import time as _time
    from datetime import datetime, timedelta

    from sounddetector import autotrain
    from sounddetector.train import train
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["training"].update({"auto": True, "auto_day": "sunday", "auto_hour": 3, "model": "logistic"})
    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    train(store, FakeYamNet(), "knock", tmp_path)
    server = Server(cfg, store)
    server._yamnet = FakeYamNet()

    def wait():
        for _ in range(600):
            if not server.jobs.running:
                return
            _time.sleep(0.1)
        raise AssertionError("training did not finish")

    tz = datetime.now().astimezone().tzinfo
    sat = datetime(2026, 12, 19, 12, 0, tzinfo=tz)
    assert not server.auto_tick(sat)  # switched on: the first check is the next slot
    assert "last_check" in autotrain.read_state(tmp_path)
    assert not server.auto_tick(sat + timedelta(hours=1))
    sunday = datetime(2026, 12, 20, 3, 30, tzinfo=tz)
    assert not server.auto_tick(sunday)  # a slot passed, but nothing was labeled
    assert "nothing to do" in autotrain.read_state(tmp_path)["last_run"]["outcome"]
    assert not server.auto_tick(sunday + timedelta(minutes=10))  # the week's check is done
    store.set_label(store.save(noise(3), {"source": "door"}, enforce_rate=False)["id"], "not_knock")
    next_sunday = sunday + timedelta(days=7)
    assert server.auto_tick(next_sunday)
    wait()
    outcome = autotrain.read_state(tmp_path)["last_run"]["outcome"]
    assert outcome.startswith("knock: ") and ("active" in outcome)
    assert server.auto_status()["enabled"] and server.auto_status()["last_run"]["outcome"] == outcome
    # Off means off.
    cfg["training"]["auto"] = False
    assert not server.auto_tick(next_sunday + timedelta(days=7))


def test_auto_settings_are_validated(tmp_path):
    conf = tmp_path / "config.yaml"
    conf.write_text(f"data_dir: {tmp_path}\n")
    cfg = config.load(conf)
    assert cfg["training"]["auto"] is False  # off until switched on
    config.save_settings(cfg, {"training": {"auto": True, "auto_day": "Friday", "auto_hour": 4}})
    saved = config.load(conf)["training"]
    assert (saved["auto"], saved["auto_day"], saved["auto_hour"]) == (True, "friday", 4)
    with pytest.raises(ValueError):
        config.save_settings(cfg, {"training": {"auto_day": "someday"}})
    with pytest.raises(ValueError):
        config.save_settings(cfg, {"training": {"auto_hour": 24}})


def test_one_clip_scored_by_every_model(tmp_path):
    from sounddetector.train import score_with_every_model, train

    store = ClipStore(tmp_path)
    _labeled_dataset(store)
    train(store, FakeYamNet(), "knock", tmp_path)
    fresh = store.save(knock(knock(noise(3), 1.0), 1.4), {"source": "door"}, enforce_rate=False)["id"]
    train(store, FakeYamNet(), "knock", tmp_path, activate="always")
    rows = score_with_every_model(store, FakeYamNet(), tmp_path, "knock", fresh)
    assert [r["active"] for r in rows] == [True, False]  # the active model, then the one it replaced
    assert all(0 <= r["score"] <= 1 and r["verdict"] in ("alarm", "maybe", "no") for r in rows)
    assert [r["trained_on"] for r in rows] == [None, None]  # neither saw a clip that was never labeled
    seen = next(m["id"] for m in store.all() if m["label"] == "knock")
    assert [r["trained_on"] for r in score_with_every_model(store, FakeYamNet(), tmp_path, "knock", seen)] == [
        "knock", "knock"]


def test_camera_sets_the_door_and_a_hand_edit_wins(tmp_path):
    from sounddetector.apikeys import allowed
    from sounddetector.web import Server

    cfg = config.load(None)
    cfg["data_dir"] = str(tmp_path)
    store = ClipStore(tmp_path)
    a, b, c = (store.save(noise(2), {"source": "door"}, enforce_rate=False)["id"] for _ in range(3))
    for i in (a, b):
        store.update(i, group=[a, b])
    server = Server(cfg, store)
    # The camera's answer covers every clip the sound was cut into.
    server.set_door(a, {"seen": False, "group": True})
    assert [store.get(i).get("door") for i in (a, b, c)] == ["neighbour", "neighbour", None]
    assert store.get(b)["door_by"] == "camera"
    # A hand edit wins over the camera, before and after it; clearing it brings the camera's answer back.
    assert server.set_door(a, {"door": "ours"})["door_by"] == "hand"
    assert store.set_seen(a, False)["door"] == "ours"
    assert store.set_door(a, None)["door"] == "neighbour"
    # A camera that can't tell leaves the door open rather than guessing.
    assert store.set_seen(b, None)["door"] is None
    assert [x["id"] for x in server.list_clips({"label": "all", "door": "neighbour"})["clips"]] == [a]
    assert {x["id"] for x in server.list_clips({"label": "all", "door": "none"})["clips"]} == {b, c}
    assert ClipStore(tmp_path).get(a)["door"] == "neighbour"  # saved with the clip
    for bad in ({"door": "upstairs"}, {"seen": "yes"}, {}, {"door": "ours", "seen": True}):
        with pytest.raises(ValueError):
            server.set_door(a, bad)
    assert store.get(a)["door"] == "neighbour"
    assert allowed("labeling", "POST", ["api", "clips", a, "door"])


def test_visits_keep_nearby_clips_together():
    from sounddetector.train import visits

    def at(t, **extra):
        return {"recorded_at": f"2026-12-01T{t}+02:00", **extra}

    v = visits([at("10:00:00"), at("12:00:00"), at("10:04:00"), at("10:08:00"),
                at("10:00:00", imported_from="a.mp4"), at("10:00:00", imported_from="b.mp4"),
                at("10:00:01", imported_from="a.mp4")])
    assert v[0] == v[2] == v[3] and v[4] == v[6]
    assert len({v[0], v[1], v[4], v[5]}) == 4


def test_counted_threshold_fits_the_weekly_budget():
    from sounddetector.train import counted_threshold

    scores = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.1])
    c = counted_threshold(scores, 14, 1.0)  # two weeks, one a week: two may alarm
    assert c["threshold"] == 0.81 and c["rule"]["above_threshold"] == 2 and c["rule"]["met"]
    assert c["rule"]["estimated_per_week"] == 1.0
    assert counted_threshold(scores, 14, 100)["threshold"] == 0.5  # never below the floor
    crowded = counted_threshold(np.full(50, 1.0), 14, 1.0)
    assert crowded["threshold"] == 0.99 and not crowded["rule"]["met"]


def test_threshold_moves_up_where_no_knock_is_lost():
    from sounddetector.train import counted_threshold, in_the_gap

    knocks = np.array([0.4, 0.65, 0.73, 0.9])
    assert in_the_gap(0.66, knocks) == 0.69  # halfway to 0.73: the same two knocks
    assert in_the_gap(0.73, knocks) == 0.73 and in_the_gap(0.95, knocks) == 0.95
    others = np.array([0.7, 0.68, 0.67, 0.2])
    low = counted_threshold(others, 7, 3)
    high = counted_threshold(others, 7, 3, in_the_gap(low["threshold"], knocks))
    assert (low["threshold"], low["rule"]["above_threshold"]) == (0.5, 3)
    # From 0.5 the weakest knock found is 0.65, and halfway there is 0.57.
    assert high["threshold"] == 0.57 and high["rule"]["met"]
    tight = counted_threshold(others, 7, 2)["threshold"]
    assert tight == 0.68
    raised = counted_threshold(others, 7, 2, in_the_gap(tight, knocks))
    assert raised["threshold"] == 0.7 and raised["rule"]["estimated_per_week"] == 1.0


def test_rhythm_tells_a_knock_from_a_single_thud():
    from sounddetector.clipcheck import FEATURES, RHYTHM_FEATURES, features, rhythm

    three = rhythm(knock(knock(knock(noise(3), 1.0), 1.2), 1.4))
    one = rhythm(knock(noise(3), 1.0))
    gap, gaps = RHYTHM_FEATURES.index("gap"), RHYTHM_FEATURES.index("knock_gaps")
    assert three[gaps] == 2 and three[gap] == pytest.approx(0.2, abs=0.02) and one[gaps] == 0
    for samples in (np.zeros(SAMPLE_RATE, np.int16), np.zeros(0, np.int16)):  # silence, nothing
        f = features(np.zeros(0), np.zeros(0), samples)
        assert f.shape == (len(FEATURES),) and np.isfinite(f).all()


def _weeks_of_sounds(store):
    """Three weeks: a visit with a knock on most days, a chime and an unlabeled thud on every day."""
    from datetime import datetime

    # From noon: counted from the time of the run, sounds slipped past midnight in a late one.
    noon = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0).timestamp()
    for d in range(1, 25):
        when = noon - d * 86400 + 3600 * (d % 2)
        k = store.save(knock(knock(noise(3), 1.0), 1.25), {"source": "door", "recorded_at": when}, enforce_rate=False)
        store.set_label(k["id"], "knock")
        store.set_seen(k["id"], d % 3 != 0)
        c = store.save(chime(noise(3), 1.0), {"source": "door", "recorded_at": when + 900}, enforce_rate=False)
        store.set_label(c["id"], "doorbell_chime")
        store.set_seen(c["id"], False)
        u = store.save(chime(noise(3), 1.0, freq=2000), {"source": "door", "recorded_at": when + 1800},
                       enforce_rate=False)
        store.set_seen(u["id"], True)


def test_clip_check_is_trained_saved_and_reported_by_door(tmp_path):
    from sounddetector.app import model_outputs
    from sounddetector.features import sample_features
    from sounddetector.train import train

    store = ClipStore(tmp_path)
    _weeks_of_sounds(store)
    report = train(store, FakeYamNet(), "knock", tmp_path, false_alarms_per_week=2)
    assert report["clip_check"] and report["grouped_by"] == "visit" and report["visits"] == 24
    rule = report["threshold_rule"]
    # Counted on the real sounds, unlabeled ones included, not scaled up from the labeled ones.
    assert rule["counted_days"] >= 20 and rule["everyday_sounds"] == 48
    doors = report["by_door"]
    assert doors["ours"]["clips"] == 16 and doors["neighbour"]["clips"] == 8 and doors["unknown"]["clips"] == 0
    assert doors["ours"]["found"] + doors["neighbour"]["found"] == report["cv"]["true_positives"]
    assert all(t["per_week_at_door"] <= t["per_week"] for t in report["thresholds"])
    assert report["maybe"]["threshold"] >= 0.5
    model = load_targets(tmp_path, ["knock"], FakeYamNet.sha256)["knock"]
    assert model.check and model.live_threshold == report["live_threshold"]

    def score(samples):
        return model_outputs({"knock": model}, sample_features(FakeYamNet(), samples), samples)["scores"]["knock"]

    assert score(knock(knock(noise(3), 1.0), 1.25)) > 0.5 > score(chime(noise(3), 1.0))
    # A threshold set by hand is for the clip's score; the live detector is never looser than it.
    by_hand = load_targets(tmp_path, ["knock"], FakeYamNet.sha256, {"knock": 0.98})["knock"]
    assert by_hand.threshold == 0.98 and by_hand.live_threshold >= 0.98
    # Without the check, or with too few clips for it, the window score decides, as before.
    plain = train(store, FakeYamNet(), "knock", tmp_path, clip_check=False, activate="always")
    assert not plain["clip_check"] and plain["live_threshold"] == plain["threshold"]


def test_a_knock_the_live_detector_missed_turns_the_sensor_on():
    from sounddetector.app import App, TargetState

    model = type("M", (), {"threshold": 0.7, "maybe_threshold": 0.6, "check": {}})()
    app = object.__new__(App)
    app.models, app.states, app.publisher = {"knock": model}, {"knock": TargetState()}, None
    app.ring = Ring(30)
    assert app._late_detections({"scores": {"knock": 0.65}}, set()) == set()
    assert not app.states["knock"].on
    assert app._late_detections({"scores": {"knock": 0.8}}, {"knock"}) == set()  # it had fired already
    assert app._late_detections({"scores": {"knock": 0.8}}, set()) == {"knock"}
    assert app.states["knock"].on
