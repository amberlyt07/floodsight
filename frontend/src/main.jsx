import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  SunIcon,
  MoonIcon,
  VideoCameraIcon,
  StackIcon,
  FlaskIcon,
  WavesIcon,
  PulseIcon,
  BellRingingIcon,
  MapTrifoldIcon,
} from "@phosphor-icons/react";
import "./style.css";
import MalaysiaMap from "./MalaysiaMap";

const active = (j) => j && ["queued", "running", "stopping"].includes(j.status);
const fmt = (v, digits = 1) =>
  v == null ? "Unavailable" : Number(v).toFixed(digits);
const localTime = (v) => (v ? new Date(v).toLocaleString() : "Unknown");
async function api(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok)
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : "Request could not be completed.",
    );
  return body;
}
function Badge({ value }) {
  return (
    <span className={`badge ${value}`}>{value?.replaceAll("_", " ")}</span>
  );
}
function Chart({ rows, field, title, unit }) {
  if (!rows.length) return null;
  const values = rows.map((r) => r[field]);
  const max = Math.max(1, ...values),
    min = Math.min(0, ...values);
  const end = Math.max(1, rows.at(-1).elapsed_seconds);
  const points = rows
    .map(
      (r, i) =>
        `${(r.elapsed_seconds / end) * 620},${130 - ((values[i] - min) / (max - min)) * 120}`,
    )
    .join(" ");
  return (
    <div className="chart">
      <h3>{title}</h3>
      <div className="chart-layout">
        <div className="chart-y-axis" aria-hidden="true">
          <span>{fmt(max)}</span>
          <span>{fmt((max + min) / 2)}</span>
          <span>{fmt(min)}</span>
        </div>
        <div className="chart-plot">
          <svg
            viewBox="0 0 620 140"
            preserveAspectRatio="none"
            role="img"
            aria-label={`${title}, from 0 to ${fmt(end)} seconds, values ${fmt(min)} to ${fmt(max)}`}
          >
            {[10, 70, 130].map((y) => (
              <line
                key={y}
                x1="0"
                x2="620"
                y1={y}
                y2={y}
                stroke="var(--chart-grid)"
              />
            ))}
            <polyline
              points={points}
              fill="none"
              stroke="var(--chart-line)"
              strokeWidth="2.5"
              vectorEffect="non-scaling-stroke"
            />
          </svg>
          <div className="chart-x-axis" aria-hidden="true">
            <span>0 s</span>
            <span>{fmt(end)} seconds</span>
          </div>
        </div>
      </div>
      <small>{unit}</small>
    </div>
  );
}

function App() {
  const [theme, setTheme] = useState(
    () => document.documentElement.dataset.theme || "dark",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "dark" ? "#091a1e" : "#f0f5f6");
    try {
      localStorage.setItem("floodsight.theme", theme);
    } catch {
      /* Theme still works when storage is unavailable. */
    }
  }, [theme]);
  const [config, setConfig] = useState(null),
    [samples, setSamples] = useState([]),
    [history, setHistory] = useState([]);
  const [tab, setTab] = useState("malaysia"),
    [kind, setKind] = useState("sample"),
    [sample, setSample] = useState("");
  const [file, setFile] = useState(null),
    [stream, setStream] = useState(""),
    [name, setName] = useState("");
  const [known, setKnown] = useState(false),
    [location, setLocation] = useState(""),
    [lat, setLat] = useState(""),
    [lon, setLon] = useState("");
  const [date, setDate] = useState(""),
    [time, setTime] = useState(""),
    [zone, setZone] = useState("Asia/Kuala_Lumpur");
  const [rules, setRules] = useState(null),
    [limit, setLimit] = useState(60),
    [alert, setAlert] = useState("high");
  const [job, setJob] = useState(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const socket = useRef(null);
  const refreshHistory = () =>
    api("/api/analyses")
      .then(setHistory)
      .catch((e) => setError(e.message));
  useEffect(() => {
    if (tab === "research")
      api("/api/config")
        .then(setConfig)
        .catch((e) => setError(e.message));
  }, [tab]);
  useEffect(() => {
    Promise.all([api("/api/config"), api("/api/samples")])
      .then(([c, s]) => {
        setConfig(c);
        setRules(c.thresholds);
        setSamples(s);
        setSample(s[0]?.id || "");
        setLimit(c.max_frames);
      })
      .catch((e) => setError(e.message));
    refreshHistory();
  }, []);
  useEffect(() => {
    if (!job?.id || !active(job)) return;
    let cancelled = false,
      polling;
    const poll = () => {
      if (!polling)
        polling = setInterval(
          () =>
            api(`/api/analyses/${job.id}`)
              .then((j) => {
                if (!cancelled) setJob(j);
                if (!active(j)) {
                  clearInterval(polling);
                  refreshHistory();
                }
              })
              .catch((e) => setError(e.message)),
          1000,
        );
    };
    const ws = new WebSocket(
      `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/api/analyses/${job.id}/ws`,
    );
    socket.current = ws;
    ws.onmessage = (e) => {
      const j = JSON.parse(e.data);
      setJob(j);
      if (!active(j)) refreshHistory();
    };
    ws.onerror = poll;
    ws.onclose = () => {
      if (!cancelled) poll();
    };
    return () => {
      cancelled = true;
      clearInterval(polling);
      ws.close();
    };
  }, [job?.id, !!active(job)]);
  useEffect(() => {
    setKnown(false);
    setDate("");
    setTime("");
    setLocation("");
    setLat("");
    setLon("");
    setName("");
  }, [kind, sample, file]);
  async function start(e) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      if (kind === "upload" && !file)
        throw new Error("Choose a video to upload.");
      if (known && (!lat.trim() || !lon.trim()))
        throw new Error("Enter the source latitude and longitude.");
      if (known && kind !== "stream" && (!date || !time))
        throw new Error("Enter the recording date and time.");
      const label =
        name.trim() ||
        (kind === "sample"
          ? `Dataset clip ${sample.replace(".mp4", "")}`
          : kind === "upload"
            ? file.name
            : "Live camera");
      const meta = {
        name: label,
        source_type: kind,
        location: known
          ? location.trim() || "User-specified location"
          : "Unknown location",
        latitude: known ? Number(lat) : null,
        longitude: known ? Number(lon) : null,
        recorded_at: known && kind !== "stream" ? `${date}T${time}` : null,
        timezone: zone,
      };
      const data = new FormData();
      data.append("metadata", JSON.stringify(meta));
      data.append("thresholds", JSON.stringify(rules));
      data.append("max_frames", limit);
      data.append("alert_level", alert);
      if (kind === "sample") data.append("sample_id", sample);
      else if (kind === "upload") data.append("file", file);
      else data.append("stream_url", stream);
      setJob(await api("/api/analyses", { method: "POST", body: data }));
      setTab("analyze");
      refreshHistory();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  const latest = job?.rows?.at(-1),
    running = active(job),
    rows = job?.rows || [];
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>
      <aside className="app-sidebar" aria-label="Main navigation">
        <a className="brand" href="/" aria-label="FloodSight home">
          <WavesIcon
            className="brand-mark"
            size={30}
            weight="regular"
            aria-hidden="true"
          />
          <div>
            <strong>
              Flood<span>Sight</span>
            </strong>
            <small>FLOOD MONITORING</small>
          </div>
        </a>
        <div className="nav-section-label">WORKSPACE</div>
        <nav aria-label="Dashboard sections">
          {[
            ["malaysia", "Malaysia overview", MapTrifoldIcon],
            ["analyze", "Analyse footage", VideoCameraIcon],
            ["saved", "Saved analyses", StackIcon],
            ["evaluation", "Research & limitations", FlaskIcon],
          ].map(([id, label, Icon]) => (
            <button
              key={id}
              aria-current={tab === id ? "page" : undefined}
              className={tab === id ? "selected" : ""}
              onClick={() => {
                setTab(id);
                if (id === "saved") refreshHistory();
              }}
            >
              <Icon size={18} weight="regular" aria-hidden="true" />
              <span>{label}</span>
              {id === "saved" && (
                <span className="count">{history.length}</span>
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="workspace-status">
            <PulseIcon size={17} aria-hidden="true" />
            <span>{running ? "Assessment running" : "Local workspace"}</span>
          </div>
          <p>Video + weather assessment</p>
          <small>Capstone research prototype</small>
        </div>
      </aside>
      <div className="app-body">
        <header className="topbar">
          <div className="breadcrumb">
            FLOODSIGHT <span>/</span>{" "}
            {tab === "malaysia"
              ? "MALAYSIA"
              : tab === "analyze"
                ? "ASSESSMENT"
                : tab === "saved"
                  ? "HISTORY"
                  : "RESEARCH"}
          </div>
          <div className="topbar-actions">
            <span className="local-status">
              <PulseIcon size={14} aria-hidden="true" />{" "}
              {running ? "PROCESSING" : "LOCAL"}
            </span>
            <button
              className="theme-toggle"
              type="button"
              role="switch"
              aria-checked={theme === "dark"}
              aria-label="Dark mode"
              title={
                theme === "dark"
                  ? "Switch to light mode"
                  : "Switch to dark mode"
              }
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            >
              {theme === "dark" ? (
                <MoonIcon size={17} aria-hidden="true" />
              ) : (
                <SunIcon size={17} aria-hidden="true" />
              )}
              <span>{theme === "dark" ? "Dark mode" : "Light mode"}</span>
            </button>
          </div>
        </header>
        <main id="main-content" tabIndex={-1}>
          <div className="page-intro">
            <div>
              <h1>
                {tab === "malaysia"
                  ? "Malaysia flood watch"
                  : tab === "analyze"
                    ? "Flood assessment"
                    : tab === "saved"
                      ? "Analysis history"
                      : "Research evaluation"}
              </h1>
              <p>
                {tab === "malaysia"
                  ? "Explore official river-level observations across Malaysia."
                  : tab === "analyze"
                    ? "Monitor visible flood coverage with weather from the same place and time."
                    : tab === "saved"
                      ? "Revisit your sources, assessment results and recorded alerts."
                      : "Inspect model results, evaluation methods and their limitations."}
              </p>
            </div>
            <div className="scope-note">
              {tab === "malaysia" ? "Public monitoring" : "Observed severity"}
              <br />
              {tab === "malaysia"
                ? "No upload required"
                : "Video + weather evidence"}
            </div>
          </div>
          {tab === "analyze" && (
            <section className="summary-grid" aria-label="Assessment summary">
              <div className="summary-card">
                <div className="summary-label">
                  <VideoCameraIcon size={16} aria-hidden="true" /> CURRENT
                  SOURCE
                </div>
                <strong className="source-summary">
                  {job?.source?.name || "Ready for footage"}
                </strong>
                <small>
                  {job
                    ? `${job.source.source_type} · ${job.status}`
                    : "Choose a recording or camera stream"}
                </small>
              </div>
              <div className="summary-card">
                <div className="summary-label">
                  <WavesIcon size={16} aria-hidden="true" /> FLOOD COVERAGE
                </div>
                <strong>
                  {latest ? fmt(latest.coverage_roll_mean) : "—"}
                  <span>{latest ? "%" : ""}</span>
                </strong>
                <small>
                  {latest
                    ? "Smoothed visible image coverage"
                    : "No assessment yet"}
                </small>
              </div>
              <div className="summary-card">
                <div className="summary-label">
                  <BellRingingIcon size={16} aria-hidden="true" /> RECORDED
                  ALERTS
                </div>
                <strong>
                  {job ? String(job.alerts.length).padStart(2, "0") : "—"}
                </strong>
                <small>
                  {job
                    ? `Threshold crossings · from ${job.alert_level}`
                    : "Alerts appear during an assessment"}
                </small>
              </div>
            </section>
          )}
          {error && (
            <div role="alert" className="notice error">
              {error}
              <button aria-label="Dismiss error" onClick={() => setError("")}>
                ×
              </button>
            </div>
          )}
          {tab === "malaysia" ? (
            <MalaysiaMap />
          ) : !config ? (
            <div className="panel">Loading dashboard…</div>
          ) : tab === "analyze" ? (
            <div className="workspace">
              <form className="panel controls" onSubmit={start}>
                <p className="eyebrow">01 / VIDEO SOURCE</p>
                <h2>Set up an assessment</h2>
                <label>
                  Source type
                  <select
                    value={kind}
                    onChange={(e) => {
                      setKind(e.target.value);
                      setKnown(false);
                    }}
                    disabled={running}
                  >
                    <option value="sample">Dataset sample</option>
                    <option value="upload">Upload a recording</option>
                    <option value="stream">Live camera stream</option>
                  </select>
                </label>
                {kind === "sample" ? (
                  <>
                    <label>
                      Sample clip
                      <select
                        value={sample}
                        onChange={(e) => setSample(e.target.value)}
                        disabled={running}
                      >
                        {samples.map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <p className="help">
                      Dataset footage from Parepare, Indonesia. Exact recording
                      times and sites are unknown; weather is unavailable unless
                      you supply verified details.
                    </p>
                  </>
                ) : kind === "upload" ? (
                  <label>
                    Video file
                    <input
                      type="file"
                      accept=".mp4,.mov,.avi"
                      onChange={(e) => setFile(e.target.files[0])}
                      disabled={running}
                    />
                    <small>MP4, MOV or AVI · up to 200 MB</small>
                  </label>
                ) : (
                  <label>
                    Stream address
                    <input
                      type="url"
                      placeholder="rtsp://camera/stream or https://…"
                      value={stream}
                      onChange={(e) => setStream(e.target.value)}
                      disabled={running}
                    />
                    <small>
                      RTSP or HTTP(S) camera feed. Stream addresses are not
                      saved with results.
                    </small>
                  </label>
                )}
                <label>
                  Source name <span className="optional">optional</span>
                  <input
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="e.g. Campus entrance camera"
                    maxLength="160"
                    disabled={running}
                  />
                </label>
                <div className="divider" />
                <p className="eyebrow">02 / MATCHING WEATHER</p>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={known}
                    onChange={(e) => setKnown(e.target.checked)}
                    disabled={running}
                  />
                  {kind === "stream"
                    ? "I know this camera’s location"
                    : "I know where and when this was recorded"}
                </label>
                {known ? (
                  <>
                    <label>
                      Location name
                      <input
                        value={location}
                        onChange={(e) => setLocation(e.target.value)}
                        disabled={running}
                      />
                    </label>
                    <div className="pair">
                      <label>
                        Latitude
                        <input
                          type="number"
                          step="any"
                          min="-90"
                          max="90"
                          required
                          value={lat}
                          onChange={(e) => setLat(e.target.value)}
                          disabled={running}
                        />
                      </label>
                      <label>
                        Longitude
                        <input
                          type="number"
                          step="any"
                          min="-180"
                          max="180"
                          required
                          value={lon}
                          onChange={(e) => setLon(e.target.value)}
                          disabled={running}
                        />
                      </label>
                    </div>
                    {kind !== "stream" && (
                      <>
                        <div className="pair">
                          <label>
                            Recording date
                            <input
                              type="date"
                              required
                              value={date}
                              onChange={(e) => setDate(e.target.value)}
                              disabled={running}
                            />
                          </label>
                          <label>
                            Recording time
                            <input
                              type="time"
                              step="1"
                              required
                              value={time}
                              onChange={(e) => setTime(e.target.value)}
                              disabled={running}
                            />
                          </label>
                        </div>
                        <label>
                          Recording timezone
                          <input
                            required
                            value={zone}
                            onChange={(e) => setZone(e.target.value)}
                            disabled={running}
                          />
                        </label>
                      </>
                    )}
                    <p className="help">
                      Weather is matched to these details. Use actual recording
                      metadata; the upload time is not the recording time.
                    </p>
                  </>
                ) : (
                  <div className="notice quiet">
                    Visual analysis only. Missing weather will not be treated as
                    zero rainfall.
                  </div>
                )}
                <details>
                  <summary>Thresholds & processing</summary>
                  <p className="help">
                    Changes apply to the rule rating and alerts in the next
                    assessment. The trained model’s rating remains separate.
                  </p>
                  {Object.entries(rules).map(([key, v]) => (
                    <div key={key}>
                      <p className="field-title">
                        {
                          {
                            coverage_pct: "Coverage (%)",
                            rate_of_change_pct_per_sec:
                              "Coverage change (percentage points/s)",
                            rainfall_mm_per_hr: "Rainfall (mm over one hour)",
                          }[key]
                        }
                      </p>
                      <div className="pair">
                        {["medium", "high"].map((level) => (
                          <label key={level}>
                            {level}
                            <input
                              type="number"
                              step="0.1"
                              min="0"
                              value={v[level]}
                              onChange={(e) =>
                                setRules({
                                  ...rules,
                                  [key]: {
                                    ...v,
                                    [level]: Number(e.target.value),
                                  },
                                })
                              }
                              disabled={running}
                            />
                          </label>
                        ))}
                      </div>
                    </div>
                  ))}
                  <div className="pair">
                    <label>
                      Sampled frame limit
                      <input
                        type="number"
                        min="1"
                        max="2000"
                        value={limit}
                        onChange={(e) => setLimit(Number(e.target.value))}
                        disabled={running}
                      />
                    </label>
                    <label>
                      Alert from
                      <select
                        value={alert}
                        onChange={(e) => setAlert(e.target.value)}
                        disabled={running}
                      >
                        <option value="high">High</option>
                        <option value="medium">Medium</option>
                      </select>
                    </label>
                  </div>
                </details>
                <button
                  className="primary"
                  type="submit"
                  disabled={busy || running || (!sample && kind === "sample")}
                >
                  {busy
                    ? "Starting…"
                    : running
                      ? "Assessment in progress…"
                      : kind === "stream"
                        ? "Start monitoring"
                        : "Analyse video"}
                </button>
                {running && (
                  <button
                    className="stop"
                    type="button"
                    onClick={() =>
                      api(`/api/analyses/${job.id}/stop`, { method: "POST" })
                        .then(setJob)
                        .catch((e) => setError(e.message))
                    }
                    disabled={job.status === "stopping"}
                  >
                    {job.status === "stopping"
                      ? "Stopping…"
                      : "Stop assessment"}
                  </button>
                )}
              </form>
              <section className="results" aria-label="Analysis results">
                {!job ? (
                  <div className="panel empty">
                    <WavesIcon
                      className="water-icon"
                      size={56}
                      weight="light"
                      aria-hidden="true"
                    />
                    <p className="eyebrow">READY WHEN YOU ARE</p>
                    <h2>Start with a video.</h2>
                    <p>
                      Choose a sample or upload footage to see floodwater
                      highlighted, track its coverage, and assess severity.
                    </p>
                    <div className="steps">
                      <span>01 Detect floodwater</span>
                      <span>02 Track coverage</span>
                      <span>03 Assess severity</span>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="panel">
                      <div className="result-heading">
                        <div>
                          <p className="eyebrow">ASSESSMENT RESULTS</p>
                          <h2>{job.source.name}</h2>
                        </div>
                        <Badge value={job.status} />
                      </div>
                      <p className="help">
                        {job.source.location} · {job.source.source_type} ·{" "}
                        {job.source.recorded_at
                          ? `Recorded ${localTime(job.source.recorded_at)}`
                          : job.source.source_type === "stream"
                            ? "Live capture time"
                            : "Recording time unknown"}
                      </p>
                      {job.error && (
                        <div role="alert" className="notice error">
                          {job.error}
                        </div>
                      )}
                      <div
                        role="status"
                        className={`notice ${latest?.weather_status === "matched" ? "matched" : "quiet"}`}
                      >
                        {latest?.weather_status === "unavailable" &&
                        job.source.latitude !== null
                          ? "No matched weather reading is available. Visual evidence only. "
                          : ""}
                        {job.weather_message}
                      </div>
                      {latest && (
                        <>
                          <div className="frames">
                            {[
                              ["original", "Original frame"],
                              ["overlay", "Detected floodwater"],
                            ].map(([id, label]) => (
                              <figure key={id}>
                                <img
                                  src={`/api/analyses/${job.id}/image/${id}?v=${rows.length}`}
                                  alt={label}
                                />
                                <figcaption>{label}</figcaption>
                              </figure>
                            ))}
                          </div>
                          <div className="metrics">
                            <div>
                              <span>Flood coverage</span>
                              <strong>
                                {fmt(latest.coverage_roll_mean)}
                                <small>%</small>
                              </strong>
                            </div>
                            <div>
                              <span>Coverage change</span>
                              <strong>
                                {fmt(latest.rate_of_change_pct_per_sec, 2)}
                                <small> pp/s</small>
                              </strong>
                            </div>
                            <div>
                              <span>Hourly rainfall</span>
                              <strong>
                                {latest.rainfall_mm_per_hr == null
                                  ? "—"
                                  : fmt(latest.rainfall_mm_per_hr)}
                                <small>
                                  {latest.rainfall_mm_per_hr == null
                                    ? "unavailable"
                                    : " mm"}
                                </small>
                              </strong>
                            </div>
                          </div>
                          <div className="risk-grid">
                            <div>
                              <span>Trained model severity</span>
                              <Badge value={latest.model_risk} />
                              <small>
                                {latest.model_basis === "fused"
                                  ? "Video + matched weather"
                                  : "Visual evidence only"}
                              </small>
                            </div>
                            <div>
                              <span>Adjustable rule severity</span>
                              <Badge value={latest.rule_risk} />
                              <small>
                                {latest.weather_status === "matched"
                                  ? "Coverage, change & rainfall thresholds"
                                  : "Coverage & change thresholds; weather missing"}
                              </small>
                            </div>
                          </div>
                          {["medium", "high"].includes(latest.rule_risk) &&
                            ["low", "medium", "high"].indexOf(
                              latest.rule_risk,
                            ) >=
                              ["low", "medium", "high"].indexOf(
                                job.alert_level,
                              ) && (
                              <div role="alert" className="notice warning">
                                {latest.rule_risk.toUpperCase()} severity
                                threshold reached. This is an observed-severity
                                alert, not a future flood forecast.
                              </div>
                            )}
                          <p className="help">
                            Weather: {latest.weather_source || "unavailable"}
                            {latest.weather_time
                              ? ` · hourly period ending ${localTime(latest.weather_time)}`
                              : ""}
                          </p>
                          <p className="help">
                            {job.model_info?.model_note ||
                              "This saved analysis used the original prototype classifiers trained on proxy-weather data."}
                          </p>
                          {job.processing_seconds != null && (
                            <p className="help">
                              Processing time: {fmt(job.processing_seconds)} s ·{" "}
                              {fmt(job.sampled_frames_per_second)} sampled
                              frames/s, including model loading and weather
                              lookup.
                            </p>
                          )}
                        </>
                      )}
                      <div className="progress">
                        <span
                          style={{
                            width: `${(rows.length / job.max_frames) * 100}%`,
                          }}
                        />
                      </div>
                      <div className="result-footer">
                        <span>
                          {rows.length} / {job.max_frames} sampled frames ·{" "}
                          {fmt(latest?.elapsed_seconds || 0)} seconds of source
                          footage
                        </span>
                        <span>
                          {job.status === "completed"
                            ? "Completed"
                            : job.status}
                        </span>
                      </div>
                    </div>
                    {latest && (
                      <div className="panel">
                        <Chart
                          rows={rows}
                          field="coverage_roll_mean"
                          title="Flood coverage over time"
                          unit="Percentage of the image identified as floodwater; not water depth."
                        />
                        <Chart
                          rows={rows}
                          field="rate_of_change_pct_per_sec"
                          title="Change in coverage"
                          unit="Percentage points per second, calculated from source timing."
                        />
                        <div className="downloads">
                          {!running && (
                            <a
                              className="button"
                              href={`/api/analyses/${job.id}/download/csv`}
                            >
                              Download timeline CSV
                            </a>
                          )}
                          <a
                            className="button"
                            href={`/api/analyses/${job.id}/download/metadata`}
                            target="_blank"
                            rel="noreferrer"
                          >
                            View source & analysis details
                          </a>
                        </div>
                        <h3>Alert history</h3>
                        {job.alerts.length ? (
                          <ul>
                            {job.alerts.map((a, i) => (
                              <li key={i}>
                                <Badge value={a.level} /> at{" "}
                                {fmt(a.elapsed_seconds)} s ·{" "}
                                {a.basis === "fused"
                                  ? "video + weather"
                                  : "visual evidence only"}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <p className="help">
                            No configured alert threshold has been crossed.
                          </p>
                        )}
                      </div>
                    )}
                  </>
                )}
              </section>
            </div>
          ) : tab === "saved" ? (
            <section className="panel">
              <p className="eyebrow">YOUR LOCAL RECORD</p>
              <h2>Saved analyses</h2>
              <p className="help">
                Actual analysis sessions saved on this computer. Dataset clips
                are not assigned to invented monitoring sites.
              </p>
              {!history.length ? (
                <p>No analyses yet. Start with a sample in Analyse footage.</p>
              ) : (
                <div className="history">
                  {history.map((j) => (
                    <button
                      key={j.id}
                      onClick={() =>
                        api(`/api/analyses/${j.id}`)
                          .then((j) => {
                            setJob(j);
                            setTab("analyze");
                          })
                          .catch((e) => setError(e.message))
                      }
                    >
                      <div>
                        <strong>{j.source.name}</strong>
                        <small>
                          {j.source.location} · {localTime(j.created_at)}
                        </small>
                      </div>
                      <Badge value={j.status} />
                    </button>
                  ))}
                </div>
              )}
            </section>
          ) : (
            <section className="panel research">
              <p className="eyebrow">RESEARCH & EVIDENCE</p>
              <h2>What these results establish</h2>
              <p>{config.model_note}</p>
              <div className="notice quiet">{config.evaluation_protocol}</div>
              {config.external_baseline && (
                <>
                  <h3>Published water-segmentation benchmark</h3>
                  <p className="help">
                    Evaluated {localTime(config.external_baseline.created_at)} ·{" "}
                    {config.external_baseline.n_frames} identical held-out frames.
                    Checkpoint and test-data hashes verified unchanged.
                  </p>
                  {Object.entries(config.external_baseline.metrics || {}).map(
                    ([variant, m]) => (
                      <div className="evaluation-row" key={variant}>
                        <strong>
                          {variant === "published_water_baseline"
                            ? "V-FloodNet published image model"
                            : "FloodSight evaluated YOLO checkpoint"}
                        </strong>
                        <span>IoU {fmt(m.iou, 3)}</span>
                        <span>F1 {fmt(m.f1, 3)}</span>
                        <span>Recall {fmt(m.recall, 3)}</span>
                      </div>
                    ),
                  )}
                  <div className="notice quiet">
                    This external model comparison uses different architectures,
                    training data and input sizes. It does not isolate the effect
                    of fine-tuning. Recording metadata and event independence
                    still need verification; full research completion remains pending.
                  </div>
                  <p className="help">
                    The baseline is the image component of{" "}
                    <a
                      href="https://github.com/xmlyqing00/V-FloodNet"
                      target="_blank"
                      rel="noreferrer"
                    >
                      V-FloodNet
                    </a>
                    , which segments visible water, including permanent water.
                    An item-level audit of its original training sources remains unavailable.
                  </p>
                </>
              )}
              <h3>Latest proposal comparisons</h3>
              {config.research_run ? (
                <>
                  <p className="help">
                    Run {config.research_run.created_at} ·{" "}
                    {config.research_run.status}
                    {" · Active classifier: "}
                    {config.classifier_status}
                  </p>
                  <h4>Untouched pretrained versus fine-tuned</h4>
                  <p>
                    {config.research_run.segmentation?.conclusion ||
                      config.research_run.segmentation?.reason ||
                      "Evaluation in progress."}
                  </p>
                  {Object.entries(
                    config.research_run.segmentation?.metrics || {},
                  ).map(([variant, m]) => (
                    <div className="evaluation-row" key={variant}>
                      <strong>{variant.replaceAll("_", " ")}</strong>
                      <span>IoU {fmt(m.iou, 3)}</span>
                      <span>F1 {fmt(m.f1, 3)}</span>
                      <span>{m.n_images} held-out frames</span>
                    </div>
                  ))}
                  <h4>Weather-fusion ablation</h4>
                  <p>
                    {config.research_run.classifier?.conclusion ||
                      config.research_run.classifier?.reason ||
                      "Evaluation in progress."}
                  </p>
                  {Object.entries(
                    config.research_run.classifier?.metrics || {},
                  ).map(([variant, m]) => (
                    <div className="evaluation-row" key={variant}>
                      <strong>{variant.replaceAll("_", " ")}</strong>
                      <span>Accuracy {fmt(m.test_accuracy * 100)}%</span>
                      <span>Macro F1 {fmt(m.test_f1_macro, 4)}</span>
                    </div>
                  ))}
                  {!!config.research_run.pending?.length && (
                    <div className="notice quiet">
                      <strong>Evidence still needed</strong>
                      <ul>
                        {config.research_run.pending.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </>
              ) : (
                <p className="help">
                  No new comparison run has been saved yet.
                </p>
              )}
              <h3>Saved segmentation evaluation</h3>
              {Object.entries(config.segmentation_metrics).map(
                ([variant, m]) => (
                  <div className="evaluation-row" key={variant}>
                    <strong>
                      {variant === "pretrained"
                        ? "COCO initialisation → flood fine-tuning"
                        : "Random initialisation → flood training"}
                    </strong>
                    <span>IoU {fmt(m.iou, 3)}</span>
                    <span>F1 {fmt(m.f1, 3)}</span>
                    <span>{m.n_images} held-out frames</span>
                  </div>
                ),
              )}
              <p className="help">{config.baseline_note}</p>
              <h3>Saved classifier evaluation (legacy protocol)</h3>
              <p className="help">
                Agreement with threshold-derived labels on proxy-weather data;
                these scores do not establish forecasting accuracy.
              </p>
              {Object.entries(config.classification_metrics || {}).map(
                ([variant, m]) => (
                  <div className="evaluation-row" key={variant}>
                    <strong>{variant.replaceAll("_", " ")}</strong>
                    <span>Accuracy {fmt(m.test_accuracy * 100)}%</span>
                    <span>Macro F1 {fmt(m.test_f1_macro, 3)}</span>
                  </div>
                ),
              )}
              <h3>Before making deployment claims</h3>
              <ul>
                <li>
                  Use footage with verified recording times and locations to
                  train and test weather fusion.
                </li>
                <li>
                  Keep each event together during training, tuning and held-out
                  evaluation.
                </li>
                <li>
                  Test non-flood scenes, reflections, wet roads, poor visibility
                  and different locations.
                </li>
                <li>
                  Compare video-only, weather-only and combined models; report
                  whether weather actually helps.
                </li>
              </ul>
              <p className="help">
                This software measures visible flood coverage and classifies
                observed severity. It does not measure water depth or forecast
                future inundation.
              </p>
            </section>
          )}
          <footer>
            FloodSight · Capstone research prototype{" "}
            <span>Video evidence. Traceable weather. Clear limitations.</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
