import React, { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  ArrowsClockwiseIcon,
  ArrowSquareOutIcon,
  MapPinIcon,
} from "@phosphor-icons/react";
import "./malaysia-map.css";

const labels = {
  danger: "Danger",
  warning: "Warning",
  alert: "Alert",
  normal: "Normal",
  outdated: "Outdated",
  unavailable: "Unavailable",
};
const colors = {
  danger: "#dc473e",
  warning: "#c87913",
  alert: "#c1a019",
  normal: "#218773",
  outdated: "#77858f",
  unavailable: "#77858f",
};
const bounds = {
  malaysia: [
    [0.8, 99.5],
    [7.5, 119.6],
  ],
  peninsula: [
    [1.15, 99.5],
    [6.9, 104.6],
  ],
  borneo: [
    [0.8, 109.5],
    [7.5, 119.6],
  ],
};
const recent = (station) =>
  ["danger", "warning", "alert", "normal"].includes(station.status);
const date = (value) =>
  value
    ? new Intl.DateTimeFormat("en-MY", {
        dateStyle: "medium",
        timeStyle: "short",
        timeZone: "Asia/Kuala_Lumpur",
      }).format(new Date(value)) + " MYT"
    : "Time unavailable";

export default function MalaysiaMap() {
  const [data, setData] = useState(null),
    [loading, setLoading] = useState(true),
    [error, setError] = useState("");
  const [state, setState] = useState("all"),
    [view, setView] = useState("alerts"),
    [selected, setSelected] = useState(null);
  const [tilesFailed, setTilesFailed] = useState(false);
  const element = useRef(null),
    map = useRef(null),
    markers = useRef(null),
    markerIndex = useRef(new Map());
  const inFlight = useRef(false);
  async function refresh() {
    if (inFlight.current) return;
    inFlight.current = true;
    setLoading(true);
    try {
      const response = await fetch("/api/malaysia/river-stations");
      if (!response.ok)
        throw new Error("The Malaysia monitoring service is unavailable.");
      const body = await response.json();
      setData(body);
      setSelected((previous) =>
        previous
          ? body.stations.find((station) => station.id === previous.id) || null
          : null,
      );
      setError("");
    } catch (failure) {
      setError(failure.message);
    } finally {
      inFlight.current = false;
      setLoading(false);
    }
  }
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 300000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    const instance = L.map(element.current, {
      scrollWheelZoom: false,
    }).fitBounds(bounds.malaysia);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    })
      .on("tileerror", () => setTilesFailed(true))
      .addTo(instance);
    markers.current = L.layerGroup().addTo(instance);
    map.current = instance;
    const resize = new ResizeObserver(() => instance.invalidateSize());
    resize.observe(element.current);
    return () => {
      resize.disconnect();
      instance.remove();
      map.current = null;
    };
  }, []);
  const scoped = useMemo(
    () =>
      (data?.stations || []).filter(
        (station) => state === "all" || station.state === state,
      ),
    [data, state],
  );
  const visible = useMemo(
    () =>
      scoped.filter(
        (station) =>
          view === "all" ||
          (view === "reporting"
            ? recent(station)
            : ["danger", "warning", "alert"].includes(station.status)),
      ),
    [scoped, view],
  );
  const states = useMemo(
    () =>
      [
        ...new Set((data?.stations || []).map((station) => station.state)),
      ].sort(),
    [data],
  );
  useEffect(() => {
    if (!markers.current) return;
    markers.current.clearLayers();
    markerIndex.current.clear();
    for (const station of visible) {
      const marker = L.circleMarker([station.latitude, station.longitude], {
        radius: recent(station) && station.status !== "normal" ? 7 : 4,
        color: colors[station.status],
        fillColor: colors[station.status],
        fillOpacity: recent(station) ? 0.85 : 0.35,
        weight: 2,
      });
      const tooltip = document.createElement("span");
      tooltip.textContent = `${station.name} · ${labels[station.status]}`;
      marker
        .bindTooltip(tooltip)
        .on("click", () => setSelected(station))
        .addTo(markers.current);
      markerIndex.current.set(station.id, marker);
    }
  }, [visible]);
  useEffect(() => {
    setSelected(null);
    if (state === "all") map.current?.fitBounds(bounds.malaysia);
    else if (scoped.length)
      map.current?.fitBounds(
        scoped.map((station) => [station.latitude, station.longitude]),
        { padding: [35, 35], maxZoom: 9 },
      );
  }, [state, view]);
  function reset() {
    setState("all");
    setView("alerts");
    setSelected(null);
    map.current?.fitBounds(bounds.malaysia);
  }
  function inspect(station) {
    setSelected(station);
    map.current?.setView([station.latitude, station.longitude], 11);
    markerIndex.current.get(station.id)?.openTooltip();
  }
  const counts = Object.fromEntries(
    Object.keys(labels).map((level) => [
      level,
      scoped.filter((station) => station.status === level).length,
    ]),
  );
  const hasData = !!data?.fetched_at;
  return (
    <div className="malaysia-overview">
      <section
        className="summary-grid"
        aria-label="Malaysia river monitoring summary"
      >
        {[
          ["danger", "Danger stations"],
          ["warning", "Warning stations"],
          ["reporting", "Reporting stations"],
        ].map(([key, title]) => (
          <div className={`summary-card map-stat ${key}`} key={key}>
            <div className="summary-label">{title}</div>
            <strong>
              {hasData
                ? key === "reporting"
                  ? scoped.filter(recent).length
                  : counts[key]
                : "—"}
            </strong>
            <small>
              {state === "all" ? "Across Malaysia" : state} · readings within 2
              hours
            </small>
          </div>
        ))}
      </section>
      {(error || data?.error) && (
        <div className="notice warning" role="status">
          {error || data.error}
          {hasData
            ? ` Showing the last fetched observations from ${date(data.fetched_at)}.`
            : " No current station data is available."}
        </div>
      )}
      <section
        className="panel malaysia-panel"
        aria-label="Malaysia river warning map"
      >
        <div className="map-panel-heading">
          <div>
            <h2>Malaysia river watch</h2>
            <p className="help">
              Public InfoBanjir observations · no upload needed
            </p>
          </div>
          <button
            type="button"
            className="button map-refresh"
            onClick={refresh}
            disabled={loading}
          >
            <ArrowsClockwiseIcon size={16} aria-hidden="true" />
            {loading ? "Updating…" : "Refresh"}
          </button>
        </div>
        <div className="map-filters">
          <label>
            State
            <select
              value={state}
              onChange={(event) => setState(event.target.value)}
            >
              <option value="all">All Malaysia</option>
              {states.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
          <label>
            Show
            <select
              value={view}
              onChange={(event) => {
                setView(event.target.value);
                setSelected(null);
              }}
            >
              <option value="alerts">Recent alerts</option>
              <option value="reporting">All reporting stations</option>
              <option value="all">Include outdated / unavailable</option>
            </select>
          </label>
          <button type="button" className="button" onClick={reset}>
            Reset view
          </button>
        </div>
        <p className="map-meaning">
          Markers show river-level alerts, not confirmed flooded roads or flood
          boundaries.
        </p>
        <div
          className="national-map"
          ref={element}
          role="region"
          aria-label="Interactive Malaysia river station map. Station details are also available in the list below."
        />
        <div className="map-bottom">
          <div className="map-region-buttons" aria-label="Map region">
            <button
              className="button"
              onClick={() => map.current?.fitBounds(bounds.peninsula)}
            >
              Peninsular Malaysia
            </button>
            <button
              className="button"
              onClick={() => map.current?.fitBounds(bounds.borneo)}
            >
              Sabah & Sarawak
            </button>
          </div>
          <span className="help">
            {hasData
              ? `${visible.length} stations shown`
              : loading
                ? "Fetching station observations…"
                : "Station observations unavailable"}
          </span>
        </div>
        <div className="map-legend" aria-label="Map legend">
          {Object.entries(labels).map(([key, label]) => (
            <span key={key}>
              <i style={{ background: colors[key] }} />
              {label}
            </span>
          ))}
        </div>
        {tilesFailed && (
          <p className="notice quiet">
            Some map tiles could not load. Station readings and the location
            list remain available.
          </p>
        )}
        {hasData && !visible.length && (
          <p className="notice quiet">
            No stations match these filters. This does not establish that the
            area is free of flooding. Choose “All reporting stations” for wider
            coverage.
          </p>
        )}
        <div className="map-source">
          <span>
            Source:{" "}
            <a
              href="https://publicinfobanjir.water.gov.my/"
              target="_blank"
              rel="noreferrer"
            >
              JPS / Public InfoBanjir{" "}
              <ArrowSquareOutIcon size={13} aria-hidden="true" />
            </a>
          </span>
          <span>
            {hasData
              ? `Fetched ${date(data.fetched_at)}`
              : "Awaiting source data"}
          </span>
        </div>
      </section>
      <div className="map-detail-grid">
        <section className="panel map-station-list">
          <h2>Stations in this view</h2>
          <p className="help">
            {view === "alerts"
              ? "Recent danger, warning and alert readings."
              : "Select a station to inspect its reading and source."}
          </p>
          <div className="station-scroll">
            {visible.map((station) => (
              <button
                key={station.id}
                className={`station-row ${selected?.id === station.id ? "selected" : ""}`}
                onClick={() => inspect(station)}
              >
                <span>
                  <strong>{station.name}</strong>
                  <small>
                    {station.district} · {station.state}
                  </small>
                </span>
                <span className={`river-status ${station.status}`}>
                  {labels[station.status]}
                </span>
              </button>
            ))}
            {!visible.length && (
              <p className="help">
                {loading
                  ? "Loading observations…"
                  : "No matching station readings."}
              </p>
            )}
          </div>
        </section>
        <section className="panel station-detail" aria-live="polite">
          <MapPinIcon size={24} aria-hidden="true" />
          <h2>{selected ? selected.name : "Inspect a station"}</h2>
          {selected ? (
            <>
              <span className={`river-status ${selected.status}`}>
                {labels[selected.status]}
              </span>
              <p>
                {selected.district} · {selected.state}
              </p>
              <dl>
                <div>
                  <dt>River level</dt>
                  <dd>
                    {selected.water_level_m == null
                      ? "Unavailable"
                      : `${selected.water_level_m.toFixed(2)} m`}
                  </dd>
                </div>
                <div>
                  <dt>Observed</dt>
                  <dd>{date(selected.observed_at)}</dd>
                </div>
                <div>
                  <dt>Trend</dt>
                  <dd>{selected.trend || "Unavailable"}</dd>
                </div>
                <div>
                  <dt>River</dt>
                  <dd>{selected.river || selected.basin || "Unavailable"}</dd>
                </div>
              </dl>
              {selected.status === "outdated" && (
                <p className="notice quiet">
                  This reading is over 2 hours old. Last reported level:{" "}
                  {labels[selected.reported_status]}. It is excluded from
                  current warning counts.
                </p>
              )}
              <p className="help">
                River level uses the station’s reference datum. It is not
                floodwater depth on the surrounding land.
              </p>
              <a href={selected.source_url} target="_blank" rel="noreferrer">
                View official station graph{" "}
                <ArrowSquareOutIcon size={14} aria-hidden="true" />
              </a>
            </>
          ) : (
            <p className="help">
              Choose a marker or station in the list for its water level, update
              time and official graph.
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
