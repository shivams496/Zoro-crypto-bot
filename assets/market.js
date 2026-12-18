export default function market({ parentElement, data }) {
  // All dynamic text is escaped. Candle arrays contain UTC seconds, O, H, L, C and RSI.
  const { markets, trades, live, positions } = data;
  const esc = (v) =>
    String(v)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  const usd = (n) =>
    n == null
      ? "—"
      : "$" +
        n.toLocaleString("en-US", {
          minimumFractionDigits: Math.abs(n) < 1 && n !== 0 ? 4 : 2,
          maximumFractionDigits: Math.abs(n) < 1 ? 4 : 2,
        });
  const delta = (n) =>
    n == null ? "—" : (n > 0 ? "+" : "") + n.toFixed(2) + "%";
  const tone = (n) => (n == null ? "" : n >= 0 ? "up" : "down");
  const stamp = (t, short = false) => {
    const d = new Date(t);
    if (!Number.isFinite(d.valueOf())) return "—";
    return (
      (short
        ? ""
        : d.toLocaleDateString("en-GB", {
            day: "2-digit",
            month: "short",
            timeZone: "UTC",
          }) + " · ") + d.toISOString().slice(11, 16)
    );
  };
  const paths = {
    line: "M3 18 10 10 14 14 21 5M15 5h6v6",
    candles: "M7 3v4m0 10v4M4 7h6v10H4zM17 2v3m0 9v5m-3-14h6v9h-6z",
    down: "M6 9l6 6 6-6",
    expand: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
    shrink: "M9 4v5H4m16 0h-5V4M4 15h5v5m6 0v-5h5",
    up: "M5 19 19 5M6 5h13v13",
    loss: "M5 5 19 19M6 19h13V6",
    watch: "M5 3h14v18l-7-5-7 5Z",
    trades: "M3 8h18l-5-5M21 16H3l5 5",
    summary: "M2 12h5l3-8 4 16 3-8h5",
    right: "M4 12h16m-6-6 6 6-6 6",
  };
  const icon = (id) =>
    `<svg viewBox="0 0 24 24" class="ico" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[id]}"/></svg>`;
  const logos = {
    BTC: '<circle cx="16" cy="16" r="16" fill="#ff981a"/><g transform="rotate(14 16 16)" fill="#fff"><path d="M10 8h7c7 0 8 6 4 8 5 2 3 8-4 8h-7v-2h2V10h-2zm6 3v4c5 0 5-4 0-4m0 6v4c6 0 6-4 0-4" fill-rule="evenodd"/><path d="M13 6h2v3h-2zm4 0h2v3h-2zm-4 17h2v3h-2zm4 0h2v3h-2z"/></g>',
    ETH: '<circle cx="16" cy="16" r="16" fill="#637aeb"/><path fill="white" d="M16 4 8 17l8 4 8-4zM8 18.5 16 28l8-9.5-8 4.5z"/><path fill="#b2c6ff" d="M16 4v17l8-4zM16 23v5l8-9.5z"/><path fill="#293567" opacity=".35" d="m16 13-8 4 8 4 8-4z"/>',
    BNB: '<circle cx="16" cy="16" r="16" fill="#f3b91a"/><path fill="#fff" d="M16 4l7 7-3 3-4-4-4 4-3-3zm0 24-7-7 3-3 4 4 4-4 3 3zM4 16l3-3 3 3-3 3zm9 0 3-3 3 3-3 3zm9 0 3-3 3 3-3 3z"/>',
    SOL: '<circle cx="16" cy="16" r="15.5" stroke="#344043" fill="#050607"/><path fill="#43fbb5" d="M9 8h17l-3.4 4h-17z"/><path fill="#55a7fa" d="M6 14h17l3.2 4h-17z"/><path fill="#b666ff" d="M9 20h17l-3.4 4h-17z"/>',
    ADA:
      '<circle cx="16" cy="16" r="16" fill="#2761d6"/>' +
      Array.from(
        { length: 6 },
        (_, i) =>
          `<g transform="rotate(${60 * i} 16 16)" fill="white"><circle cx="16" cy="11.5" r="1.9"/><circle cx="16" cy="5" r=".9"/><circle cx="20" cy="8.8" r="1.2"/><circle cx="19" cy="4" r=".5"/></g>`,
      ).join(""),
  };
  const coin = (sym) =>
    Object.hasOwn(logos, sym)
      ? `<svg class="coin" aria-hidden="true" viewBox="0 0 32 32">${logos[sym]}</svg>`
      : "";
  const root = document.createElement("div");
  root.className = "terminal";
  parentElement.querySelector("#zoro-mount").replaceChildren(root);
  const $ = (s) => root.querySelector(s);
  const saved = (parentElement.zoroState ??= {});
  let selected =
    markets.find((m) => m.ticker === saved.ticker && m.bars.length) ||
    markets.find((m) => m.bars.length) ||
    markets[0];
  let hours = saved.hours || 168,
    style = saved.style || "line",
    expanded = false,
    watchPeriod = saved.watchPeriod || 24,
    allTrades = false;
  const ranges = [
    [24, "1D"],
    [72, "3D"],
    [168, "1W"],
    [336, "2W"],
  ];
  const change = (bars, h) =>
    bars.length > h ? 100 * (bars.at(-1)[4] / bars.at(-1 - h)[4] - 1) : null;
  const label = (h) => ranges.find((r) => r[0] === h)?.[1] || h + "h";
  const spark = (bars, percent) => {
    if (!bars.length) return "<span></span>";
    const close = bars.slice(watchPeriod === 1 ? -2 : -25).map((b) => b[4]);
    const lo = Math.min(...close),
      spread = Math.max(...close) - lo;
    const pts = close
      .map(
        (v, i) =>
          `${(i * 100) / (close.length - 1)},${spread ? 32 - (28 * (v - lo)) / spread : 18}`,
      )
      .join(" ");
    return `<svg aria-hidden="true" class="spark ${tone(percent)}" viewBox="0 0 100 36" preserveAspectRatio="none"><polyline points="${pts}" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
  };
  function watch() {
    return (
      `<div class="section"><span class="flex">${icon("watch")}Watchlist</span><div class="seg">${[1, 24].map((h) => `<button aria-label="${h} hour change" data-watch="${h}" aria-pressed="${watchPeriod === h}">${h}H</button>`).join("")}</div></div>` +
      markets
        .map(({ ticker, name, bars }, i) => {
          const p = change(bars, watchPeriod);
          return `<button class="market" data-market="${i}" aria-pressed="${ticker === selected.ticker}" ${bars.length ? "" : "disabled"}>
          <span class="identity">${coin(ticker)}<span>${esc(ticker)}<span class="secondary">${esc(name)}</span></span></span>
          ${spark(bars, p)}<span class="right">${usd(bars.at(-1)?.[4])}<span class="delta ${tone(p)}">${bars.length ? delta(p) : "No candles"}</span></span></button>`;
        })
        .join("")
    );
  }
  function history() {
    const rows = trades.slice(0, allTrades ? 20 : 5).map((t) => {
      const market = t.market.split("-")[0],
        action = t.action.toUpperCase();
      const side = action.includes("SHORT")
        ? "down"
        : action.includes("LONG")
          ? "up"
          : "";
      const date = /([zZ]|[+-]\d\d:?\d\d)$/.test(t.time)
        ? t.time
        : t.time + "Z";
      return `<tr><td><span class="identity">${coin(market)}${esc(market)}</span></td><td><span class="chip ${side}">${esc(action)}</span></td><td class="right">${usd(t.price)}</td><td class="right ${tone(t.pnl)}">${t.pnl == null ? "—" : (t.pnl < 0 ? "−" : t.pnl > 0 ? "+" : "") + usd(Math.abs(t.pnl))}</td><td class="right">${stamp(date)}</td></tr>`;
    });
    return `<div class="section"><span class="flex">${icon("trades")}Recent paper trades</span>${trades.length > 5 ? `<button class="view" data-task="history">${allTrades ? "Show less" : "View all " + trades.length}${icon("right")}</button>` : ""}</div>
       ${!live && rows.length ? '<div class="note">Local snapshot · trade API unavailable</div>' : ""}
       ${
         rows.length
           ? `<div class="tablewrap"><table><thead><tr><th>Market</th><th>Action</th><th class="right">Fill price</th><th class="right">Realized P&amp;L</th><th class="right">Time (UTC)</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`
           : `<div class="empty">${live ? "No paper trades recorded yet." : "Trade log unavailable."}</div>`
       }`;
  }
  function summary() {
    const available = markets.filter((m) => m.bars.length);
    const stats = [
      ["Markets with quotes", available.length + " / " + markets.length],
      ["Open paper positions", positions ?? "—"],
      [
        "Latest candle",
        available.length
          ? stamp(1000 * Math.max(...available.map((m) => m.bars.at(-1)[0]))) +
            " UTC"
          : "—",
      ],
      ["Quote source", data.demo ? "Sample data" : "Yahoo Finance"],
      [
        "Trade records",
        data.demo
          ? "Sample data"
          : live
            ? "Database"
            : trades.length
              ? "Local snapshot"
              : "Unavailable",
      ],
    ];
    return `<div class="section"><span class="flex">${icon("summary")}Scanner overview</span></div><div class="stats">${stats.map(([k, v]) => `<div class="stat">${k}<strong>${esc(v)}</strong></div>`).join("")}</div>`;
  }
  root.innerHTML = `<div class="layout"><section class="panel chart"></section><section class="panel watch"></section><section class="panel history">${history()}</section><section class="panel">${summary()}</section></div>`;
  let candles = [],
    pointer = null;
  function render() {
    pointer = null;
    $(".layout").classList.toggle("expanded", expanded);
    $(".watch").innerHTML = watch();
    const { bars, ticker, name } = selected;
    if (!bars.length) {
      $(".chart").innerHTML =
        '<div class="empty">Hourly candles are unavailable. Check the scanner or try again later.</div>';
      return;
    }
    if (bars.length <= hours)
      hours =
        ranges.filter(([h]) => bars.length > h).at(-1)?.[0] || bars.length - 1;
    candles = bars.slice(-hours - 1);
    const hasOHLC = candles.every((c) => c.slice(1, 4).every(Number.isFinite));
    if (!hasOHLC) style = "line";
    const p = change(bars, hours),
      last = bars.at(-1);
    const high = Math.max(...candles.slice(1).map((c) => c[2] ?? c[4])),
      low = Math.min(...candles.slice(1).map((c) => c[3] ?? c[4]));
    const buttons = ranges
      .map(
        ([h, l]) =>
          `<button data-hours="${h}" aria-pressed="${hours === h}" ${bars.length > h ? "" : "disabled"}>${l}</button>`,
      )
      .join("");
    const options = markets
      .map(
        (m, i) =>
          `<button class="option flex" data-market="${i}" ${m.bars.length ? "" : "disabled"}>${coin(m.ticker)}${esc(m.name)} · ${esc(m.ticker)}</button>`,
      )
      .join("");
    $(".chart").innerHTML = `<div class="flex top"><div><div class="menu">
      <button class="pair" data-task="select" aria-expanded="false">${coin(ticker)} ${esc(name)} <small>${esc(ticker)}/USD</small>${icon("down")}</button>
      <div class="choices" hidden>${options}</div></div>
      <div class="readout" aria-live="polite"><strong class="price">${usd(last[4])}</strong><span class="chip ${tone(p)}">${icon(p >= 0 ? "up" : "loss")}${delta(p)} · ${label(hours)}</span></div></div>
      <div class="controls"><div class="seg">${buttons}</div><div class="seg">
      <button data-style="line" aria-label="Line chart" aria-pressed="${style === "line"}">${icon("line")}</button>
      <button data-style="candles" aria-label="Candlestick chart" aria-pressed="${style === "candles"}" ${hasOHLC ? "" : "disabled"}>${icon("candles")}</button></div>
      <button class="iconbtn" data-task="expand" aria-label="${expanded ? "Restore" : "Expand"} chart">${icon(expanded ? "shrink" : "expand")}</button></div></div>
      <div class="plot" tabindex="0" role="group" aria-label="${esc(name)} hourly chart. Use arrow keys to inspect prices."><canvas></canvas><div class="tooltip" role="status" hidden></div></div>
      <div class="flex foot"><div><span>${label(hours)} high</span>${usd(high)}</div><div><span>${label(hours)} low</span>${usd(low)}</div><div><span>RSI (14)</span>${last[5]?.toFixed(1) ?? "—"}</div><div><span>Last close · UTC</span>${stamp(last[0] * 1000)}</div></div>`;
    const area = $(".plot");
    area.onpointermove = (e) => {
      pointer = { x: e.clientX - area.getBoundingClientRect().left };
      draw();
    };
    area.onpointerleave = area.onblur = () => {
      pointer = null;
      draw();
    };
    area.onkeydown = (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(e.key))
        return;
      e.preventDefault();
      const idx = pointer?.i ?? candles.length - 1;
      pointer =
        e.key === "Escape"
          ? null
          : {
              i:
                e.key === "Home"
                  ? 0
                  : e.key === "End"
                    ? candles.length - 1
                    : Math.max(
                        0,
                        Math.min(
                          candles.length - 1,
                          idx + (e.key === "ArrowLeft" ? -1 : 1),
                        ),
                      ),
            };
      draw();
    };
    draw();
  }

  function draw() {
    const canvas = $("canvas");
    if (!canvas || !canvas.clientWidth) return;
    const ctx = canvas.getContext("2d"),
      w = canvas.clientWidth,
      h = canvas.clientHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.scale(dpr, dpr);
    const stick = style === "candles",
      size = candles.length,
      last = candles.at(-1)[4];
    const color = last >= candles[0][4] ? "#54ebae" : "#ff7388";
    const lo = Math.min(...candles.map((c) => c[stick ? 3 : 4])),
      hi = Math.max(...candles.map((c) => c[stick ? 2 : 4]));
    const diff = hi - lo || lo * 0.005;
    const min = lo - 0.09 * diff,
      max = hi + 0.09 * diff,
      bottom = h - 28;
    ctx.font = "11px system-ui";
    const right = w - Math.ceil(ctx.measureText(usd(hi)).width) - 16;
    const X = (i) => 5 + ((right - 12) * i) / (size - 1),
      Y = (v) => 9 + ((max - v) / (max - min)) * (bottom - 12);
    const line = (x, y, a, b, c, dash = [], width = 1) => {
      ctx.strokeStyle = c;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(a, b);
      ctx.stroke();
    };
    ctx.fillStyle = "#93a4a8";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    const decimals = hi >= 1000 ? 0 : hi >= 1 ? 2 : 4;
    for (let n = 0; n < 5; n++) {
      const val = max - ((max - min) * n) / 4,
        y = Y(val);
      line(0, y, right, y, "#273235", [3, 4]);
      if (Math.abs(y - Y(last)) > 16)
        ctx.fillText(
          val.toLocaleString("en-US", { maximumFractionDigits: decimals }),
          w - 4,
          y,
        );
    }
    const ticks = right > 530 ? 6 : right > 350 ? 4 : 2;
    for (let n = 0; n <= ticks; n++) {
      const i = Math.round((n * (size - 1)) / ticks),
        t = candles[i][0] * 1000;
      const caption =
        hours <= 24
          ? stamp(t, true)
          : new Date(t).toLocaleDateString("en-GB", {
              day: "2-digit",
              month: "short",
              timeZone: "UTC",
            });
      ctx.textAlign = n === 0 ? "left" : n === ticks ? "right" : "center";
      ctx.fillText(caption, X(i), h - 9);
    }
    ctx.setLineDash([]);
    if (stick) {
      const width = Math.max(1, ((right - 12) / size) * 0.68);
      candles.forEach(([, o, high, low, c], i) => {
        const ink = c >= o ? "#54ebae" : "#ff7388";
        line(X(i), Y(high), X(i), Y(low), ink);
        ctx.fillStyle = ink;
        ctx.fillRect(
          X(i) - width / 2,
          Y(Math.max(c, o)),
          width,
          Math.max(1, Math.abs(Y(o) - Y(c))),
        );
      });
    } else {
      const path = new Path2D();
      candles.forEach((c, i) => path.lineTo(X(i), Y(c[4])));
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.stroke(path);
      path.lineTo(X(size - 1), bottom);
      path.lineTo(X(0), bottom);
      path.closePath();
      const grad = ctx.createLinearGradient(0, 0, 0, bottom);
      grad.addColorStop(0, color + "55");
      grad.addColorStop(1, color + "02");
      ctx.fillStyle = grad;
      ctx.fill(path);
    }
    const dot = (x, y, r, c) => {
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.fill();
    };
    line(0, Y(last), right, Y(last), color + "77", [3, 4]);
    if (!stick) {
      dot(X(size - 1), Y(last), 8, color + "30");
      dot(X(size - 1), Y(last), 3.7, color);
    }
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(right, Y(last) - 10, w - right, 20, 4);
    ctx.fill();
    ctx.fillStyle = "#071312";
    ctx.textAlign = "center";
    ctx.font = "600 11px system-ui";
    ctx.fillText(usd(last), (right + w) / 2, Y(last));
    const tip = $(".tooltip");
    tip.hidden = !pointer;
    if (pointer) {
      const i =
        pointer.i ??
        Math.min(
          size - 1,
          Math.max(
            0,
            Math.round(((pointer.x - 5) / (right - 12)) * (size - 1)),
          ),
        );
      pointer.i = i;
      const [t, o, high, low, c] = candles[i];
      line(X(i), 0, X(i), bottom, "#99aaaf", [4, 4]);
      dot(X(i), Y(c), 5, color);
      dot(X(i), Y(c), 2, "white");
      tip.textContent =
        stamp(t * 1000) +
        " UTC\n" +
        (stick ? `Open ${usd(o)}\nHigh ${usd(high)}\nLow ${usd(low)}\n` : "") +
        `Close ${usd(c)}`;
      tip.style.top = "3px";
      tip.style.left =
        Math.max(
          0,
          Math.min(
            w - tip.offsetWidth,
            X(i) > w / 2 ? X(i) - tip.offsetWidth - 12 : X(i) + 12,
          ),
        ) + "px";
    }
  }
  function menu(show) {
    if (!$(".choices")) return;
    $(".choices").hidden = !show;
    $(".pair").setAttribute("aria-expanded", String(show));
  }
  root.onclick = (e) => {
    const button = e.target.closest("button");
    if (!button || button.disabled) return menu(false);
    const {
      task,
      market,
      hours: span,
      style: mode,
      watch: period,
    } = button.dataset;
    if (task === "select") return menu($(".choices").hidden);
    if (task === "history") {
      allTrades = !allTrades;
      $(".history").innerHTML = history();
      $(".view").focus({ preventScroll: true });
      return;
    }
    if (task === "expand") expanded = !expanded;
    if (period) watchPeriod = +period;
    if (market != null) selected = markets[market];
    if (span) hours = +span;
    if (mode) style = mode;
    Object.assign(saved, {
      ticker: selected.ticker,
      hours,
      style,
      watchPeriod,
    });
    const isOption = button.classList.contains("option");
    const field = Object.keys(button.dataset)[0];
    render();
    const target = isOption
      ? $(".pair")
      : $(`[data-${field}="${button.dataset[field]}"]`);
    target?.focus({ preventScroll: true });
    if (market != null && root.clientWidth <= 880)
      $(".chart").scrollIntoView({ block: "nearest" });
  };
  root.onkeydown = (e) => {
    if (e.key === "Escape") {
      if ($(".choices") && !$(".choices").hidden) {
        menu(false);
        $(".pair").focus();
      } else if (expanded) {
        expanded = false;
        render();
        $('[data-task="expand"]').focus();
      }
    }
  };
  root.onfocusout = (e) => {
    if (!e.relatedTarget?.closest(".menu")) menu(false);
  };
  render();
  const observer = new ResizeObserver(draw);
  observer.observe($(".chart"));
  return () => observer.disconnect();
}
