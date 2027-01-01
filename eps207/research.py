"""The research codes of the course, one function per step, for any region. NOT YET RUN in this form.

Collected from docs/notebooks/quakeflow_geysers.ipynb. A region is a dictionary made by make_region. Each step reads
the tables of the step before it in region["path"] and writes its own there, so that a week can start from a file:

    download_catalog, download_stations, download_waveforms -> run_phasenet -> run_gamma -> run_adloc
    -> run_hyperdd, run_skhash

Packages are imported inside the functions, so that a notebook installs only what its week needs.
"""
import json
import os
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

RELEASE = "https://github.com/AI4EPS/EPS207_Observational_Seismology/releases/download/data-2026fall/"
PHASENET_PLUS = "https://github.com/AI4EPS/models/releases/download/PhaseNet-Plus-Geysers-v2/phasenet_plus_geysers_v2.pth"
# Top of each layer (km below sea level), P speed (km/s) and Vp/Vs. NCSN Geysers model (Eberhart-Phillips & Oppenheimer, 1984)
GEYSERS_VELOCITY = {"top_km": [0.0, 1.5, 3.0, 4.25, 6.0, 8.0, 21.0], "vp": [4.43, 5.12, 5.47, 5.58, 5.62, 5.86, 7.90],
                    "vp_vs": 1.73}
RATE = 100.0      # samples per second


def fetch(name, folder="data"):
    """Path of a course data file, downloaded once."""
    path = Path(folder) / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(RELEASE + name, path)
    return path


def make_region(name, longitude, latitude, radius_km, start, end, provider, velocity, max_depth_km=30,
                network="*", channel="HH*,BH*,EH*,HN*"):
    """Describe a region. provider is the data centre, such as "NCEDC", "SCEDC" or "IRIS"; velocity is layered as
    GEYSERS_VELOCITY."""
    region = dict(name=name, path=f"local/{name}", longitude=longitude, latitude=latitude, radius_degree=radius_km / 111.19,
                  start=start, end=end, provider=provider, velocity=velocity, max_depth_km=max_depth_km,
                  network=network, channel=channel)
    os.makedirs(region["path"], exist_ok=True)
    with open(f"{region['path']}/region.json", "w") as f:
        json.dump(region, f, indent=2)
    return region


def load_region(name):
    with open(f"local/{name}/region.json") as f:
        return json.load(f)


def geysers():
    """Two days at The Geysers around the M 4.4 of 7 May 2026, with our results, so that any week can start here."""
    region = make_region("geysers", -122.803, 38.82, 40, "2026-05-07", "2026-05-09", "NCEDC", GEYSERS_VELOCITY,
                         max_depth_km=10, channel="HH*,BH*,EH*,SH*,EP*,HN*,EN*,DP*,CN*")
    if not os.path.exists(f"{region['path']}/adloc/adloc_picks.csv"):
        with tarfile.open(fetch("quakeflow_geysers_2026-05-07.tar.gz")) as tar:
            tar.extractall("local", filter="data")
    picks = f"{region['path']}/phasenet/phasenet_picks.csv"
    if not os.path.exists(picks):      # the release keeps the picks that GaMMA associated, amplitudes as log10(cm/s)
        os.makedirs(os.path.dirname(picks), exist_ok=True)
        table = pd.read_csv(f"{region['path']}/adloc/adloc_picks.csv")
        table["phase_amplitude"] = 10 ** (table.phase_amplitude - 2)
        table[["station_id", "phase_index", "phase_time", "phase_score", "phase_type", "phase_amplitude", "phase_polarity",
               "z_sign"]].to_csv(picks, index=False)
    return region


def projection(region):
    """Longitude and latitude to km east and north of the region's centre."""
    from pyproj import Proj
    return Proj(f"+proj=aeqd +lon_0={region['longitude']} +lat_0={region['latitude']} +units=km")


def add_xy(table, region):
    x, y = projection(region)(table.longitude.to_numpy(), table.latitude.to_numpy())
    return table.assign(x_km=x, y_km=y)


def read_stations(region):
    """One row for each instrument, with x_km, y_km and z_km (down, so a mountain is negative)."""
    stations = pd.read_csv(f"{region['path']}/obspy/stations.csv", na_filter=False)
    instrument = stations.channel.str[:-1]
    stations["station_id"] = stations.network + "." + stations.station + "." + stations.location + "." + instrument
    stations = stations.groupby("station_id").first().reset_index()
    return add_xy(stations, region).assign(z_km=-stations.elevation_m / 1e3)


def box(region, stations):
    """Limits (km) of the search: x, y and depth, which starts at the highest station."""
    proj, r = projection(region), region["radius_degree"]
    (x0, y0), (x1, y1) = (proj(region["longitude"] + s * r, region["latitude"] + s * r) for s in (-1, 1))
    return {"xlim_km": (x0, x1), "ylim_km": (y0, y1), "zlim_km": (min(0, stations.z_km.min()), region["max_depth_km"])}


def travel_time_table(region, stations):
    """Settings of the eikonal solver in GaMMA and ADLoc: layers of constant speed, on a grid of 0.3 km."""
    velocity = region["velocity"]
    top = velocity["top_km"]
    z = np.repeat(top, 2)[1:].tolist() + [60.0]
    vp = np.repeat(velocity["vp"], 2)
    return {"vel": {"Z": z, "P": vp.tolist(), "S": (vp / velocity["vp_vs"]).tolist()}, "h": 0.3, **box(region, stations)}


# ---- data

def download_catalog(region):
    """The public catalogue (USGS ComCat): time, magnitude, longitude, latitude, depth_km."""
    from obspy.clients.fdsn import Client
    events = Client("USGS").get_events(starttime=region["start"], endtime=region["end"], latitude=region["latitude"],
                                       longitude=region["longitude"], maxradius=region["radius_degree"])
    rows = [dict(time=e.origins[0].time.isoformat(), magnitude=e.magnitudes[0].mag, longitude=e.origins[0].longitude,
                 latitude=e.origins[0].latitude, depth_km=e.origins[0].depth / 1e3) for e in events if e.magnitudes]
    catalog = pd.DataFrame(rows).sort_values("time", ignore_index=True)
    os.makedirs(f"{region['path']}/obspy", exist_ok=True)
    catalog.to_csv(f"{region['path']}/obspy/catalog.csv", index=False)
    return catalog


def download_stations(region):
    """One row for each channel, and the instrument responses in inventory.xml."""
    from obspy.clients.fdsn import Client
    inventory = Client(region["provider"]).get_stations(
        network=region["network"], station="*", channel=region["channel"], starttime=region["start"], endtime=region["end"],
        latitude=region["latitude"], longitude=region["longitude"], maxradius=region["radius_degree"], level="response")
    rows = [dict(network=n.code, station=s.code, location=c.location_code, channel=c.code, longitude=c.longitude,
                 latitude=c.latitude, elevation_m=c.elevation, response=c.response.instrument_sensitivity.value)
            for n in inventory for s in n for c in s]
    stations = pd.DataFrame(rows).drop_duplicates(["network", "station", "location", "channel"])
    os.makedirs(f"{region['path']}/obspy", exist_ok=True)
    inventory.write(f"{region['path']}/obspy/inventory.xml", format="STATIONXML")
    stations.to_csv(f"{region['path']}/obspy/stations.csv", index=False)
    return stations


def download_waveforms(region):
    """Daily files of continuous data, with ObsPy's mass downloader. Files that are already there are kept."""
    import obspy
    from obspy.clients.fdsn.mass_downloader import CircularDomain, MassDownloader, Restrictions

    folder = f"{region['path']}/waveforms"

    def storage(network, station, location, channel, starttime, endtime):
        path = f"{folder}/{starttime.strftime('%Y/%j')}/{network}.{station}.{location}.{channel}.mseed"
        return True if os.path.exists(path) else path

    domain = CircularDomain(region["latitude"], region["longitude"], minradius=0, maxradius=region["radius_degree"])
    restrictions = Restrictions(starttime=obspy.UTCDateTime(region["start"]), endtime=obspy.UTCDateTime(region["end"]),
                                chunklength_in_sec=86400, network=region["network"], channel=region["channel"],
                                minimum_interstation_distance_in_m=0, minimum_length=0.1, reject_channels_with_gaps=False)
    MassDownloader(providers=[region["provider"]]).download(
        domain, restrictions, mseed_storage=storage, stationxml_storage=f"{folder}/stations")


# ---- picking

def read_day(files, inventory, day):
    """One instrument's day: velocity (3, T) as E, N, Z, zero where data are missing; its station_id; and z_sign, -1
    where the archive's vertical points down."""
    import obspy
    from phasenet.data.preprocess import highpass, merge_stream, orient_from_inventory, resample_trace

    stream = obspy.Stream()
    for file in files:
        stream += obspy.read(file)
    stream.remove_sensitivity(inventory)
    merge_stream(stream)
    for trace in stream:
        resample_trace(trace, RATE)
    stream = orient_from_inventory(stream, inventory)
    n = int(86400 * RATE)
    x, z_sign = np.zeros((3, n), dtype=np.float32), 1
    for trace in stream:
        c = "ENZ".index(trace.stats.channel[-1])
        trace.trim(day, day + 86400, pad=True, fill_value=0.0, nearest_sample=True)
        data = np.asarray(trace.data, dtype=float)[:n]
        if c == 2:
            z_sign = trace.stats.z_sign
            data = data * z_sign
        if trace.stats.channel[1] == "N":      # an accelerometer: integrate to velocity
            data = np.cumsum(data) / RATE
        x[c, : len(data)] = data
    s = stream[0].stats
    return highpass(x, 1.0, RATE).astype(np.float32), f"{s.network}.{s.station}.{s.location}.{s.channel[:-1]}", z_sign


def peak_amplitude(amplitude, picks, window=12.0):
    """Peak motion from each pick to the next one of the same phase, within window seconds."""
    peak = pd.Series(-1.0, index=picks.index)
    for _, group in picks.groupby("phase_type"):
        start = group.phase_index.to_numpy()
        end = np.minimum(np.append(start[1:], len(amplitude)), start + int(window * RATE))
        peak[group.index] = [amplitude[i : max(j, i + 1)].max() for i, j in zip(start, end)]
    return peak


def run_phasenet(region, threshold=0.3, model_url=PHASENET_PLUS):
    """P and S picks of every instrument and day, with PhaseNet-Plus: phasenet/phasenet_picks.csv.

    phase_polarity, on P picks, is the first motion in [-1, 1]: up is positive.
    """
    import obspy
    import torch
    from phasenet.utils.inference import detect_picks, load_checkpoint, predict_2d

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    checkpoint = Path("local/model") / Path(model_url).name
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        urlretrieve(model_url, checkpoint)
    model = load_checkpoint(str(checkpoint), device=device)
    inventory = obspy.read_inventory(f"{region['path']}/obspy/inventory.xml")

    table = []
    for folder in sorted(Path(region["path"], "waveforms").glob("????/???")):
        day = obspy.UTCDateTime(year=int(folder.parent.name), julday=int(folder.name))
        for instrument in sorted({file.stem[:-1] for file in folder.glob("*.mseed")}):
            x, station_id, z_sign = read_day([str(f) for f in folder.glob(f"{instrument}?.mseed")], inventory, day)
            out = predict_2d(model, x[:, None], device=device, max_batch_size=64)
            score = out[0] if isinstance(out, tuple) else out      # (4, 1, T): noise, P, S, P up
            picks = pd.DataFrame(detect_picks(score, [station_id], {}, None, dt_s=1 / RATE, vmin=threshold, id_key="station_id"))
            if len(picks) == 0:
                continue
            picks = picks.sort_values(["phase_type", "phase_index"], ignore_index=True)
            picks["z_sign"] = z_sign
            picks["phase_amplitude"] = peak_amplitude(np.abs(x).max(axis=0), picks)
            picks["phase_time"] = [(day + i / RATE).strftime("%Y-%m-%dT%H:%M:%S.%f")[:23] for i in picks.phase_index]
            table.append(picks)
    picks = pd.concat(table, ignore_index=True)[["station_id", "phase_index", "phase_time", "phase_score", "phase_type",
                                                 "phase_amplitude", "phase_polarity", "z_sign"]].sort_values("phase_time")
    os.makedirs(f"{region['path']}/phasenet", exist_ok=True)
    picks.to_csv(f"{region['path']}/phasenet/phasenet_picks.csv", index=False)
    return picks


# ---- association and location

def run_gamma(region, min_picks=5):
    """Group the picks into earthquakes: gamma/gamma_events.csv and gamma/gamma_picks.csv."""
    from gamma.utils import association, estimate_eps

    stations = read_stations(region)
    picks = pd.read_csv(f"{region['path']}/phasenet/phasenet_picks.csv")
    picks = picks[picks.phase_amplitude != -1]
    speed = {"P": 6.0, "S": 6.0 / 1.75}
    config = {"method": "BGMM", "oversample_factor": 5, "use_amplitude": True, "vel": speed, "proj": projection(region),
              "segment": "dbscan", "dbscan_eps": estimate_eps(stations, speed["P"]), "dbscan_min_samples": 3,
              "eikonal": travel_time_table(region, stations), **box(region, stations),
              "min_picks": min_picks, "min_p_picks": 0, "min_s_picks": 0,
              "max_residual_time": 2.0, "max_residual_amplitude": 1.0}      # s, log10(m/s)
    events, assignment = association(picks, stations, config, 0, config["method"])
    events = pd.DataFrame(events).sort_values("time")
    assignment = pd.DataFrame(assignment, columns=["pick_index", "event_index", "gamma_score"]).set_index("pick_index")
    picks = picks.join(assignment).fillna({"event_index": -1, "gamma_score": -1}).astype({"event_index": int})
    os.makedirs(f"{region['path']}/gamma", exist_ok=True)
    events.to_csv(f"{region['path']}/gamma/gamma_events.csv", index=False)
    picks.to_csv(f"{region['path']}/gamma/gamma_picks.csv", index=False)
    return events, picks


def run_adloc(region, n_iter=8, station_terms=True):
    """Locate GaMMA's earthquakes in a layered Earth, and learn a time correction for every station:
    adloc/adloc_events.csv, adloc_picks.csv (adloc_mask is 1 for the picks it kept) and adloc_stations.csv."""
    from adloc.eikonal2d import init_eikonal2d
    from adloc.sacloc2d import ADLoc
    from adloc.utils import invert_location

    stations = read_stations(region)
    stations["idx_sta"] = range(len(stations))
    terms = ["station_term_time_p", "station_term_time_s", "station_term_amplitude"]
    stations[terms] = 0.0
    events = add_xy(pd.read_csv(f"{region['path']}/gamma/gamma_events.csv", parse_dates=["time"]), region)
    events = events.assign(z_km=events.depth_km, idx_eve=range(len(events)))
    picks = pd.read_csv(f"{region['path']}/gamma/gamma_picks.csv", parse_dates=["phase_time"])
    picks["phase_type"] = picks.phase_type.map({"P": 0, "S": 1})
    picks["phase_amplitude"] = np.log10(picks.phase_amplitude) + 2      # m/s to log10(cm/s)
    picks = picks.merge(events[["event_index", "idx_eve"]], on="event_index").merge(stations[["station_id", "idx_sta"]], on="station_id")

    table = travel_time_table(region, stations) | {"station_z_km": stations.z_km.to_numpy()}
    config = {"proj": projection(region), "use_amplitude": False, "eikonal": init_eikonal2d(table), **box(region, stations),
              "min_picks": 6, "min_picks_ratio": 0.5, "min_p_picks": 1.5, "min_s_picks": 1.5, "min_score": 0.5,
              "max_residual_time": 1.0, "max_residual_amplitude": 1.0}
    estimator = ADLoc(config, eikonal=config["eikonal"])
    start = events.copy()
    for i in range(n_iter if station_terms else 1):
        picks, events = invert_location(picks, stations, config, estimator, events_init=start, iter=i)
        if not station_terms:
            break
        kept = picks[picks["mask"] == 1]
        time = kept.groupby(["idx_sta", "phase_type"]).residual_time.mean().unstack()
        stations["station_term_time_p"] += stations.idx_sta.map(time[0]).fillna(0)
        stations["station_term_time_s"] += stations.idx_sta.map(time[1]).fillna(0)
        stations["station_term_amplitude"] += stations.idx_sta.map(kept.groupby("idx_sta").residual_amplitude.median()).fillna(0)

    if "event_index" not in events:
        events["event_index"] = events.idx_eve.map(picks.drop_duplicates("idx_eve").set_index("idx_eve").event_index)
    longitude, latitude = projection(region)(events.x_km.to_numpy(), events.y_km.to_numpy(), inverse=True)
    events = events.assign(longitude=longitude, latitude=latitude, depth_km=events.z_km).sort_values("time")
    picks["phase_type"] = picks.phase_type.map({0: "P", 1: "S"})
    picks = picks.rename(columns={"mask": "adloc_mask", "residual_time": "adloc_residual_time"}).sort_values("phase_time")
    os.makedirs(f"{region['path']}/adloc", exist_ok=True)
    for name, t in (("events", events), ("picks", picks), ("stations", stations)):
        t.to_csv(f"{region['path']}/adloc/adloc_{name}.csv", index=False)
    return events


# ---- detection with templates

def run_cctorch(template, data, shift):
    """Correlate templates (B, 3, S, n) with continuous data (3, S, N) at S stations, on the GPU if there is one.

    shift (B, S) is each station's delay in samples. Returns the mean correlation (B, N) over stations and components;
    sample i is the middle of the template.
    """
    from types import SimpleNamespace

    import torch
    from cctorch import CCModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = SimpleNamespace(dt=1 / RATE, nma=0, channel_shift=0, reduce_t=False, reduce_x=True, reduce_c=True, domain="time",
                             mccc=False, use_pair_index=False, pre_fft=False, shift_t=False, normalize=True,
                             dtype=torch.float32, nlag=template.shape[-1] // 2, spectral_whitening=False)
    model = CCModel(config, device=device)
    data = torch.as_tensor(data, dtype=torch.float32, device=device)
    template = torch.as_tensor(template, dtype=torch.float32, device=device)
    out = []
    for i in range(len(template)):      # one template at a time, so that a day of data fits in a Colab GPU
        aligned = torch.stack([data[:, s].roll(-int(d), dims=-1) for s, d in enumerate(shift[i])], dim=1)
        result = model(({"data": aligned[None], "index": [0], "info": {}}, {"data": template[i : i + 1], "index": [i], "info": {}}))
        out.append(result["xcorr"][0, 0, 0] / data.shape[1])
    return torch.stack(out).numpy()


# ---- relocation and mechanisms

def run_hyperdd(region, damping=0.1):
    """Relocate ADLoc's earthquakes relative to each other, with differential times of the picks:
    hyperdd/hyperdd_catalog.csv."""
    from hyperdd.hypoDD import run_hypoDD
    from hyperdd.io.inputs import ITER_SETS_CT, write_hypodd_inputs
    from hyperdd.io.ph2dt import ph2dt

    folder = f"{region['path']}/hyperdd"
    os.makedirs(folder, exist_ok=True)
    events = pd.read_csv(f"{region['path']}/adloc/adloc_events.csv", parse_dates=["time"]).rename(columns={"event_index": "event_id"})
    stations = pd.read_csv(f"{region['path']}/adloc/adloc_stations.csv").drop_duplicates("station")
    picks = pd.read_csv(f"{region['path']}/adloc/adloc_picks.csv", parse_dates=["phase_time"]).query("adloc_mask == 1")
    picks = picks.merge(events[["event_id", "time"]], left_on="event_index", right_on="event_id")
    picks["station"] = picks.station_id.str.split(".").str[1]
    picks["travel_time"] = (picks.phase_time - picks.time).dt.total_seconds()
    picks = picks.sort_values("phase_score").drop_duplicates(["event_id", "station", "phase_type"], keep="last")

    dt, _ = ph2dt(dict(id=events.event_id.values, lat=events.latitude.values, lon=events.longitude.values, dep=events.depth_km.values),
                  dict(event_id=picks.event_id.values, station=picks.station.values, time=picks.travel_time.values,
                       weight=picks.phase_score.values, phase=picks.phase_type.values),
                  dict(station=stations.station.values, lat=stations.latitude.values, lon=stations.longitude.values),
                  maxdist=200, maxsep=10, maxngh=20, limobs_pair=8, minobs_pair=8, maxobs_pair=50, as_frame=True)
    velocity = region["velocity"]
    write_hypodd_inputs(folder, events, stations, dt, (velocity["top_km"], velocity["vp"], velocity["vp_vs"]),
                        damp=-damping, iter_sets=ITER_SETS_CT, iaq=2)
    home = os.getcwd()
    os.chdir(folder)
    try:
        run_hypoDD("hypoDD.inp", max_step_km=2.0)
    finally:
        os.chdir(home)

    columns = ["event_id", "latitude", "longitude", "depth_km", "x", "y", "z", "ex", "ey", "ez", "year", "month", "day", "hour",
               "minute", "second", "mag", "nccp", "nccs", "nctp", "ncts", "rcc", "rct", "cid"]
    catalog = pd.read_csv(f"{folder}/hypoDD.reloc", sep=r"\s+", header=None, names=columns)
    catalog["time"] = pd.to_datetime(catalog[["year", "month", "day", "hour", "minute"]]) + pd.to_timedelta(catalog.second, unit="s")
    catalog = catalog.merge(events[["event_id", "magnitude"]], on="event_id")
    catalog = catalog[["event_id", "time", "latitude", "longitude", "depth_km", "magnitude"]]
    catalog.to_csv(f"{folder}/hyperdd_catalog.csv", index=False)
    return catalog


def first_motions(region):
    """P first motions of ADLoc's earthquakes, one per event and instrument: p_polarity in [-1, 1], and the takeoff
    angle (from up) and azimuth of each ray in the layered Earth."""
    from adloc.eikonal2d import init_eikonal2d, traveltime_grad

    events = add_xy(pd.read_csv(f"{region['path']}/adloc/adloc_events.csv"), region)
    stations = add_xy(pd.read_csv(f"{region['path']}/adloc/adloc_stations.csv", dtype={"location": str}), region)
    stations["z_km"] = -stations.elevation_m / 1e3
    picks = pd.read_csv(f"{region['path']}/adloc/adloc_picks.csv").query("phase_type == 'P' and adloc_mask == 1")
    picks = picks.sort_values("phase_score").drop_duplicates(["event_index", "station_id"], keep="last")
    picks = picks[["event_index", "station_id", "phase_polarity", "z_sign"]].merge(
        events[["event_index", "x_km", "y_km", "depth_km"]], on="event_index").merge(
        stations[["station_id", "network", "station", "location", "x_km", "y_km", "z_km"]], on="station_id", suffixes=("", "_sta"))
    eikonal = init_eikonal2d(travel_time_table(region, stations) | {"station_z_km": stations.z_km.to_numpy()})
    dx, dy = (picks.x_km - picks.x_km_sta).to_numpy(), (picks.y_km - picks.y_km_sta).to_numpy()
    _, gradient = traveltime_grad(dx, dy, picks.depth_km.to_numpy(), picks.z_km_sta.to_numpy(), 0, eikonal)
    picks["takeoff"] = np.degrees(np.arccos(np.clip(gradient[:, 2] / np.linalg.norm(gradient, axis=1), -1, 1)))
    picks["azimuth"] = np.degrees(np.arctan2(-dx, -dy)) % 360
    picks["distance_km"] = np.hypot(dx, dy)
    picks["p_polarity"] = (picks.z_sign * picks.phase_polarity).round(3)
    return picks


def run_skhash(region, min_weight=0.1, bad_fraction=0.1):
    """Focal mechanisms of ADLoc's earthquakes from the P first motions: skhash/OUT/out.csv, quality A to D."""
    folder = f"{region['path']}/skhash"
    for name in ("IN", "OUT"):
        os.makedirs(f"{folder}/{name}", exist_ok=True)
    events = pd.read_csv(f"{region['path']}/adloc/adloc_events.csv", parse_dates=["time"])
    pd.DataFrame({"event_id": events.event_index, "time": events.time.dt.strftime("%Y-%m-%dT%H:%M:%S.%f"), "latitude": events.latitude,
                  "longitude": events.longitude, "depth": events.depth_km, "mag": events.magnitude, "horz_uncert_km": 0.0,
                  "vert_uncert_km": 0.0}).to_csv(f"{folder}/IN/catalog.csv", index=False)
    motion = first_motions(region)
    assert motion.takeoff.between(0, 180).all(), "SKHASH drops a reading without angles and does not say so"
    pd.DataFrame({"event_id": motion.event_index, "network": motion.network, "station": motion.station,
                  "location": motion.location.fillna("").replace("", "--"), "channel": motion.station_id.str.split(".").str[-1] + "Z",
                  "p_polarity": motion.p_polarity, "takeoff": motion.takeoff, "takeoff_uncertainty": 0.0, "azimuth": motion.azimuth,
                  "azimuth_uncertainty": 0.0, "sr_dist_km": motion.distance_km}).round(3).to_csv(f"{folder}/IN/pol.csv", index=False)
    control = {"catfile": f"{folder}/IN/catalog.csv", "fpfile": f"{folder}/IN/pol.csv", "outfile1": f"{folder}/OUT/out.csv",
               "npolmin": 8, "min_polarity_weight": min_weight, "nmc": 30, "maxout": 500, "badfrac": bad_fraction, "delmax": 60,
               "max_agap": 180, "max_pgap": 90, "cangle": 45, "prob_max": 0.2}
    with open(f"{folder}/control_file.txt", "w") as f:
        f.writelines(f"${key}\n{value}\n\n" for key, value in control.items())
    status = os.system(f"hashpy {folder}/control_file.txt > {folder}/skhash.log 2>&1")
    assert status == 0, f"SKHASH failed: read {folder}/skhash.log"
    return pd.read_csv(f"{folder}/OUT/out.csv").drop_duplicates("event_id")      # the first solution is the preferred one
