import * as maplibregl from "maplibre-gl";
import { MapboxOverlay } from "@deck.gl/mapbox";
import { TripsLayer } from "@deck.gl/geo-layers";
import "maplibre-gl/dist/maplibre-gl.css";
import maplibreWorkerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "./style.css";

import {
  loadSiteData,
  type DriftFile,
  type SiteData,
  type TripRow,
  type ZoneCollection,
} from "./data";
import {
  LOOP_MS,
  buildTripRecords,
  dayRouteKeys,
  type TripRecord,
} from "./trips";
import { buildDriftChart } from "./driftchart";
import { predictionOverlay } from "./prediction";
import { formatClock, formatDayDate, formatMinutes, formatMonthShort } from "./format";
import { getMonthSnapshot, summarizeTrips } from "./diagnostics";

maplibregl.setWorkerUrl(maplibreWorkerUrl);

const MAP_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {},
  layers: [
    {
      id: "background",
      type: "background",
      paint: { "background-color": "#111111" },
    },
  ],
};

function routesToGeoJSON(routes: SiteData["routes"], keys?: ReadonlySet<string>) {
  return {
    type: "FeatureCollection" as const,
    features: Object.entries(routes)
      .filter(([key]) => !keys || keys.has(key))
      .map(([key, coords]) => ({
        type: "Feature" as const,
        properties: { pair: key },
        geometry: { type: "LineString" as const, coordinates: coords },
      })),
  };
}

function monoErrorRgb(absMin: number): [number, number, number] {
  if (absMin <= 2.0) return [229, 229, 229]; // <= 2m: light neutral
  if (absMin <= 5.0) return [163, 163, 163]; // 2..5m: mid grey
  return [239, 68, 68]; // > 5m: crisp red highlight
}

async function tryLivePrediction(map: maplibregl.Map, zones: ZoneCollection): Promise<void> {
  const card = document.getElementById("prediction-card");
  const body = document.getElementById("prediction-body");
  if (!card || !body) return;
  try {
    const res = await fetch("predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pickup_zone_id: 161,
        dropoff_zone_id: 132,
        pickup_datetime: new Date().toISOString(),
      }),
    });
    if (!res.ok) return;
    const data = (await res.json()) as {
      minutes: number;
      interval_80: { low: number; high: number };
    };
    body.innerHTML =
      `Live API (Midtown to JFK): <strong>${formatMinutes(data.minutes)}</strong> ` +
      `(80% range ${formatMinutes(data.interval_80.low)} to ${formatMinutes(data.interval_80.high)}).`;
    card.hidden = false;
    const ov = predictionOverlay(zones, 161, 132);
    if (ov && !map.getSource("pred-link")) {
      map.addSource("pred-link", { type: "geojson", data: ov.link });
      map.addLayer({
        id: "pred-link-line",
        type: "line",
        source: "pred-link",
        paint: { "line-color": "#ffffff", "line-width": 2, "line-dasharray": [2, 1.6] },
      });
    }
  } catch {
    // Static mode: stay quiet.
  }
}

const CHART_COLORS: Record<string, string> = {
  static: "#a3a3a3",
  monthly: "#525252",
  drift_v2: "#111111",
};

function renderTimeline(
  drift: DriftFile,
  monthIdx: number,
  visible: ReadonlySet<string>,
): void {
  const el = document.getElementById("drift-chart");
  const label = document.getElementById("month-label");
  const metricsEl = document.getElementById("month-metrics");
  if (!el || !label || !metricsEl) return;

  const model = buildDriftChart(drift);
  const w = 780;
  const h = 230;
  const padL = 42;
  const padR = 18;
  const padT = 18;
  const padB = 30;
  const n = model.months.length;
  const x = (i: number) => padL + (n <= 1 ? 0 : (i / (n - 1)) * (w - padL - padR));
  const y = (v: number) =>
    padT + (1 - (v - model.yMin) / Math.max(1e-9, model.yMax - model.yMin)) * (h - padT - padB);

  const grid = [0, 0.5, 1]
    .map((f) => {
      const v = model.yMin + f * (model.yMax - model.yMin);
      const yy = y(v).toFixed(1);
      return (
        `<line x1="${padL}" y1="${yy}" x2="${w - padR}" y2="${yy}" stroke="#efefef" stroke-width="1"/>` +
        `<text x="${padL - 8}" y="${Number(yy) + 3}" text-anchor="end" font-size="11" font-family="JetBrains Mono, monospace" fill="#666666">${v.toFixed(1)}m</text>`
      );
    })
    .join("");

  const covid =
    model.covidIdx >= 0
      ? `<line x1="${x(model.covidIdx).toFixed(1)}" y1="${padT}" x2="${x(model.covidIdx).toFixed(1)}" y2="${h - padB}" stroke="#cccccc" stroke-width="1" stroke-dasharray="3 3"/>` +
        `<text x="${(x(model.covidIdx) + 6).toFixed(1)}" y="${padT + 12}" font-size="11" font-family="JetBrains Mono, monospace" fill="#666666">COVID</text>`
      : "";

  const activeKeys = ["static", "monthly", "drift_v2"].filter(
    (k) => visible.has(k) && k in drift.policies,
  );

  const lines = activeKeys
    .map((key) => {
      const pol = drift.policies[key];
      const pts: string[] = [];
      model.months.forEach((m, i) => {
        const v = pol.monthly_mae[m];
        if (Number.isFinite(v)) pts.push(`${x(i).toFixed(1)},${y(v).toFixed(1)}`);
      });
      const color = CHART_COLORS[key];
      const dash = key === "static" ? ' stroke-dasharray="5 4"' : "";
      const sw = key === "drift_v2" ? "2.4" : "1.8";
      const retrains =
        key === "drift_v2"
          ? (pol.retrain_months ?? [])
              .map((m) => model.months.indexOf(m))
              .filter((i) => i >= 0)
              .map((i) => {
                const v = pol.monthly_mae[model.months[i]];
                return Number.isFinite(v)
                  ? `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.5" fill="#ffffff" stroke="#111111" stroke-width="2"/>`
                  : "";
              })
              .join("")
          : "";
      return `<polyline fill="none" stroke="${color}" stroke-width="${sw}"${dash} stroke-linejoin="round" points="${pts.join(" ")}"/>${retrains}`;
    })
    .join("");

  const cx = x(monthIdx);
  const cursor = `<line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${h - padB}" stroke="#111111" stroke-width="1.2"/>`;
  const dots = activeKeys
    .map((key) => {
      const v = drift.policies[key].monthly_mae[model.months[monthIdx]];
      if (!Number.isFinite(v)) return "";
      return `<circle cx="${cx.toFixed(1)}" cy="${y(v).toFixed(1)}" r="4" fill="${CHART_COLORS[key]}" stroke="#ffffff" stroke-width="1.8"/>`;
    })
    .join("");

  const ticks = [0, 6, 12, 18, 24, n - 1]
    .filter((i) => i < n)
    .map(
      (i) =>
        `<text x="${x(i).toFixed(1)}" y="${h - 6}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" fill="#666666">${formatMonthShort(model.months[i])}</text>`,
    )
    .join("");

  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Monthly prediction error by retraining policy">${grid}${covid}${lines}${cursor}${dots}${ticks}</svg>`;

  const snap = getMonthSnapshot(drift, monthIdx);
  if (!snap) return;
  label.textContent = snap.month;

  const pStatic = snap.policies.find((p) => p.name === "static");
  const pMonthly = snap.policies.find((p) => p.name === "monthly");
  const pDrift = snap.policies.find((p) => p.name === "drift_v2");
  const sVol = snap.signals.find((s) => s.key === "volume_ratio");

  const parts = [
    `<span>Static: <strong>${pStatic?.mae?.toFixed(2) ?? "-"}m</strong></span>`,
    `<span>Monthly: <strong>${pMonthly?.mae?.toFixed(2) ?? "-"}m</strong></span>`,
    `<span>Drift v2: <strong>${pDrift?.mae?.toFixed(2) ?? "-"}m</strong>${pDrift?.retrained ? " (retrained)" : ""}</span>`,
  ];
  if (sVol?.value != null) {
    parts.push(`<span>Volume: <strong>${(sVol.value * 100).toFixed(0)}%</strong></span>`);
  }
  if (snap.staticCoverage != null) {
    parts.push(`<span>Frozen 80% cov: <strong>${(snap.staticCoverage * 100).toFixed(1)}%</strong></span>`);
  }
  metricsEl.innerHTML = parts.join("");
}

async function main(): Promise<void> {
  const mapEl = document.getElementById("map");
  if (!mapEl) return;

  const data = await loadSiteData();
  let colorByError = false;
  let selectedZoneId: number | null = null;
  let selectedZoneName = "";

  const map = new maplibregl.Map({
    container: mapEl,
    style: MAP_STYLE,
    center: [-73.98, 40.75],
    zoom: 11.2,
    attributionControl: { compact: true },
  });
  map.addControl(new maplibregl.NavigationControl(), "top-right");

  const dayTags = Object.keys(data.trips.trips);
  let activeTag = dayTags[0] ?? "";
  let rawRows: TripRow[] = activeTag ? (data.trips.trips[activeTag] ?? []) : [];
  let records: TripRecord[] = activeTag ? buildTripRecords(rawRows, data.routes) : [];

  const filteredRows = () =>
    selectedZoneId == null
      ? rawRows
      : rawRows.filter((r) => r.pu === selectedZoneId || r.do === selectedZoneId);

  const filteredRecords = () =>
    selectedZoneId == null
      ? records
      : records.filter((r) => r.pu === selectedZoneId || r.do === selectedZoneId);

  const updateDayStat = () => {
    const statEl = document.getElementById("day-live-stat");
    const zoneBar = document.getElementById("zone-bar");
    const zoneSummary = document.getElementById("zone-summary");
    const rows = filteredRows();
    const s = summarizeTrips(rows);
    const meta = data.trips.days[activeTag];

    if (statEl && meta) {
      statEl.textContent = `${meta.est_real_trips.toLocaleString()} trips · ${s.mae.toFixed(2)}m MAE`;
    }
    if (zoneBar && zoneSummary) {
      if (selectedZoneId == null) {
        zoneBar.hidden = true;
      } else {
        const sign = s.bias >= 0 ? "+" : "";
        zoneSummary.innerHTML =
          `<strong>${selectedZoneName}</strong>: ${rows.length} trips, ` +
          `${s.count ? s.mae.toFixed(2) + "m MAE" : "no trips"}` +
          `${s.count ? " (" + sign + s.bias.toFixed(2) + "m bias)" : ""}`;
        zoneBar.hidden = false;
      }
    }
  };

  const renderDayButtons = (onPick: (tag: string) => void) => {
    const el = document.getElementById("day-selector");
    if (!el) return;
    el.innerHTML = "";
    for (const tag of Object.keys(data.trips.days)) {
      const d = data.trips.days[tag];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "day-btn" + (tag === activeTag ? " active" : "");
      const name = tag === "covid" ? "COVID Lockdown" : "Normal Traffic";
      btn.textContent = `${name} (${formatDayDate(d.date)})`;
      btn.addEventListener("click", () => onPick(tag));
      el.appendChild(btn);
    }
  };

  const tripLayerProps = (recs: TripRecord[], currentTime: number) => ({
    id: "taxis",
    data: recs,
    getPath: (d: TripRecord) => d.path,
    getTimestamps: (d: TripRecord) => d.timestamps,
    positionFormat: "XY" as const,
    getColor: (d: TripRecord): [number, number, number] =>
      colorByError
        ? monoErrorRgb(Math.abs(d.pred_minutes - d.minutes))
        : [245, 245, 245],
    updateTriggers: { getColor: [colorByError] },
    opacity: 0.92,
    trailLength: 1500,
    currentTime,
    pickable: true,
    widthMinPixels: 2.2,
  });

  map.on("load", () => {
    map.addSource("zones", { type: "geojson", data: data.zones });
    map.addLayer({
      id: "zones-fill",
      type: "fill",
      source: "zones",
      paint: { "fill-color": "#1e1e1e", "fill-opacity": 0.9 },
    });
    map.addLayer({
      id: "zones-selected",
      type: "fill",
      source: "zones",
      filter: ["==", ["get", "location_id"], -1],
      paint: { "fill-color": "#ffffff", "fill-opacity": 0.2 },
    });
    map.addLayer({
      id: "zones-line",
      type: "line",
      source: "zones",
      paint: { "line-color": "#333333", "line-width": 0.75 },
    });

    const routesForCurrent = () =>
      routesToGeoJSON(data.routes, new Set(dayRouteKeys(filteredRows(), data.routes)));
    map.addSource("routes", { type: "geojson", data: routesForCurrent() });
    map.addLayer({
      id: "routes-line",
      type: "line",
      source: "routes",
      paint: { "line-color": "#a3a3a3", "line-width": 0.8, "line-opacity": 0.14 },
    });

    const tip = document.createElement("div");
    tip.id = "trip-tooltip";
    tip.hidden = true;
    mapEl.appendChild(tip);

    const overlay = new MapboxOverlay({
      interleaved: false,
      layers: [new TripsLayer(tripLayerProps(filteredRecords(), 0))],
      onHover: (info) => {
        const obj = info.object as TripRecord | undefined;
        if (obj && typeof obj.minutes === "number") {
          tip.textContent = `${formatMinutes(obj.minutes)} actual vs ${formatMinutes(obj.pred_minutes)} predicted`;
          tip.style.left = `${info.x + 12}px`;
          tip.style.top = `${info.y + 12}px`;
          tip.hidden = false;
        } else {
          tip.hidden = true;
        }
      },
    });
    map.addControl(overlay as unknown as maplibregl.IControl);

    map.on("mouseenter", "zones-fill", () => {
      map.getCanvas().style.cursor = "pointer";
    });
    map.on("mouseleave", "zones-fill", () => {
      map.getCanvas().style.cursor = "";
    });
    map.on("click", "zones-fill", (e) => {
      const feat = e.features?.[0];
      const id = Number(feat?.properties?.location_id);
      if (!Number.isFinite(id)) return;
      selectedZoneId = id;
      selectedZoneName = String(feat?.properties?.zone ?? `Zone ${id}`);
      map.setFilter("zones-selected", ["==", ["get", "location_id"], id]);
      (map.getSource("routes") as maplibregl.GeoJSONSource | undefined)?.setData(routesForCurrent());
      updateDayStat();
    });

    document.getElementById("zone-clear")?.addEventListener("click", () => {
      selectedZoneId = null;
      selectedZoneName = "";
      map.setFilter("zones-selected", ["==", ["get", "location_id"], -1]);
      (map.getSource("routes") as maplibregl.GeoJSONSource | undefined)?.setData(routesForCurrent());
      updateDayStat();
    });

    const clockEl = document.getElementById("clock");
    const playBtn = document.getElementById("play-pause");
    const scrubber = document.getElementById("time-scrubber") as HTMLInputElement | null;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let playing = !reduced;
    let simT = 480 * (LOOP_MS / 1440);
    let last = performance.now();

    if (playBtn) playBtn.textContent = playing ? "Pause" : "Play";
    playBtn?.addEventListener("click", () => {
      playing = !playing;
      last = performance.now();
      playBtn.textContent = playing ? "Pause" : "Play";
    });

    scrubber?.addEventListener("input", () => {
      simT = (Number(scrubber.value) / 1440) * LOOP_MS;
      last = performance.now();
    });

    const errToggle = document.getElementById("error-toggle") as HTMLInputElement | null;
    const errLegend = document.getElementById("map-error-legend");
    errToggle?.addEventListener("change", () => {
      colorByError = Boolean(errToggle.checked);
      if (errLegend) errLegend.hidden = !colorByError;
    });

    const tick = () => {
      const now = performance.now();
      const dt = now - last;
      last = now;
      if (playing) simT = (simT + dt) % LOOP_MS;
      if (clockEl) clockEl.textContent = formatClock(simT);
      if (scrubber && document.activeElement !== scrubber) {
        scrubber.value = String(Math.floor((simT / LOOP_MS) * 1440));
      }
      overlay.setProps({ layers: [new TripsLayer(tripLayerProps(filteredRecords(), simT))] });
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);

    const setDay = (tag: string) => {
      if (!(tag in data.trips.trips)) return;
      activeTag = tag;
      rawRows = data.trips.trips[tag] ?? [];
      records = buildTripRecords(rawRows, data.routes);
      (map.getSource("routes") as maplibregl.GeoJSONSource | undefined)?.setData(routesForCurrent());
      renderDayButtons(setDay);
      updateDayStat();
    };
    renderDayButtons(setDay);
    updateDayStat();
    void tryLivePrediction(map, data.zones);
  });

  if (data.drift && data.drift.months.length > 0) {
    const drift = data.drift;
    const visible = new Set(["static", "monthly", "drift_v2"]);
    const scrubber = document.getElementById("month-scrubber") as HTMLInputElement | null;
    let monthIdx = Math.max(0, drift.months.indexOf("2020-04"));

    const draw = () => renderTimeline(drift, monthIdx, visible);

    if (scrubber) {
      scrubber.max = String(drift.months.length - 1);
      scrubber.value = String(monthIdx);
      scrubber.addEventListener("input", () => {
        monthIdx = Number(scrubber.value);
        draw();
      });
    }

    document.querySelectorAll<HTMLButtonElement>("[data-month]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = drift.months.indexOf(btn.dataset.month ?? "");
        if (idx >= 0) {
          monthIdx = idx;
          if (scrubber) scrubber.value = String(idx);
          draw();
        }
      });
    });

    document.querySelectorAll<HTMLButtonElement>(".pol-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.pol ?? "";
        if (visible.has(key) && visible.size > 1) visible.delete(key);
        else visible.add(key);
        btn.setAttribute("aria-pressed", String(visible.has(key)));
        draw();
      });
    });

    draw();
  }
}

void main();
