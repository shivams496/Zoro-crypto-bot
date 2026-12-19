(function zoroIntro() {
  "use strict";
  // This script contains no runtime data or external resources.
  const doc = document,
    root = doc.documentElement;
  if (root.hasAttribute("data-zoro-opening")) return;
  root.setAttribute("data-zoro-opening", "ready");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const TAU = Math.PI * 2,
    { sin, cos, pow, abs } = Math;
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const fade = (x, a, b) => {
    const t = clamp((x - a) / (b - a));
    return t * t * (3 - 2 * t);
  };
  const ease = (x) => 1 - pow(1 - clamp(x), 4);
  function random(seed) {
    return () =>
      (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  }
  function surface(w, h) {
    const el = doc.createElement("canvas");
    el.width = Math.ceil(w);
    el.height = Math.ceil(h);
    return el.getContext("2d");
  }
  function line(c, x, y, a, b, ink, width = 1) {
    c.strokeStyle = ink;
    c.lineWidth = width;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(a, b);
    c.stroke();
  }
  function disc(c, x, y, r, ink) {
    c.fillStyle = ink;
    c.beginPath();
    c.arc(x, y, r, 0, TAU);
    c.fill();
  }
  function halo(c, x, y, r, ink) {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, ink);
    g.addColorStop(1, "transparent");
    disc(c, x, y, r, g);
  }
  function pine(c, x, y, h, rand) {
    c.beginPath();
    c.moveTo(x, y - h);
    for (const side of [1, -1]) {
      for (let i = 1; i <= 11; i++) {
        const t = i / 11;
        c.lineTo(x + side * t * h * (0.11 + rand() * 0.14), y - h * (1 - t));
        c.lineTo(x + side * t * h * 0.07, y - h * (1 - t + 0.045));
      }
      c.lineTo(x, y + h * 0.02);
      c.lineTo(x, y - h);
    }
    c.fill();
  }
  function pagoda(c, x, y, s, ink) {
    c.save();
    c.translate(x, y);
    c.scale(s, s);
    c.fillStyle = ink;
    c.fillRect(-2, -177, 4, 64);
    for (let i = 0; i < 6; i++) disc(c, 0, -168 + i * 6, 1.7 + i * 0.4, ink);
    for (let i = 0; i < 5; i++) {
      const w = 30 + 6 * i,
        top = -134 + 28 * i;
      c.fillStyle = ink;
      c.fillRect(-w * 0.56, top + 12, w * 1.12, 31);
      c.beginPath();
      c.moveTo(0, top - 5);
      for (const side of [1, -1]) {
        c.quadraticCurveTo(side * w * 0.63, top + 19, side * w, top + 9);
        c.lineTo(side * w * 0.89, top + 16);
        c.lineTo(0, top + 23);
        c.lineTo(0, top - 5);
      }
      c.fill();
      for (let j = -2; j <= 2; j++)
        c.fillRect(j * w * 0.23 - 1, top + 17, 2, 14);
      c.fillStyle = "#b8ffcb7a";
      for (let j = -2; j <= 2; j++)
        if ((i + j) % 3 !== 1) c.fillRect(j * w * 0.18 - 1, top + 23, 2, 4);
    }
    c.restore();
  }
  // Cache procedural ridgelines and conifers at five different depths.
  function range(w, h, i) {
    const c = surface(w, h),
      rand = random(628 + i * 119);
    const ink = ["#246355", "#17473f", "#0c302b", "#071e1c", "#04100f"][i];
    const seed = rand() * 70;
    const at = (u) => {
      const side = pow(abs(2 * u - 1), 1.4);
      return (
        h *
        (0.67 +
          i * 0.088 -
          side * (0.31 + 0.04 * sin(seed + u * 5)) +
          0.067 * sin(seed + u * 14) +
          0.032 * sin(seed + u * 33) +
          0.016 * sin(seed - u * 77) +
          0.006 * cos(u * 246))
      );
    };
    c.fillStyle = ink;
    c.beginPath();
    c.moveTo(0, h);
    for (let j = 0; j < w; j += 2) c.lineTo(j, at(j / w) + rand() * h * 0.009);
    c.lineTo(w, h);
    c.fill();
    if (i === 2)
      pagoda(
        c,
        w * 0.82,
        at(0.82) + 0.01 * h,
        Math.min(w * 0.00145, h * 0.0013),
        ink,
      );
    if (i > 0) {
      for (let j = 0; j < w; j += 1 + rand() * i * 2) {
        pine(
          c,
          j,
          at(j / w) + 0.011 * h,
          h * (0.008 + pow(i, 2) * (0.002 + rand() * 0.006)),
          rand,
        );
      }
    }
    return c.canvas;
  }
  function getScene(w, h) {
    const rand = random(362);
    const sky = surface(w, h);
    const bg = sky.createLinearGradient(0, 0, 0, h);
    ["#020707", "#06211f", "#19584a", "#63c59f", "#071713"].forEach(
      (color, i) => bg.addColorStop([0, 0.32, 0.56, 0.78, 1][i], color),
    );
    sky.fillStyle = bg;
    sky.fillRect(0, 0, w, h);
    for (let i = 0; i < 900; i++)
      disc(
        sky,
        rand() * w,
        rand() * h * 0.7,
        rand() * 1.2,
        "#a3ffde" + (rand() > 0.85 ? "87" : "2a"),
      );
    const layers = Array.from({ length: 5 }, (_, i) => range(w, h, i));
    const unit = Math.min(h, w * 1.18);
    const moon = surface(640, 640);
    const g = moon.createLinearGradient(200, 15, 400, 645);
    g.addColorStop(0, "#caffdf");
    g.addColorStop(0.6, "#76edb7");
    g.addColorStop(1, "#28976e");
    disc(moon, 320, 320, 317, g);
    moon.globalCompositeOperation = "source-atop";
    for (let i = 0; i < 16000; i++)
      disc(
        moon,
        rand() * 640,
        rand() * 640,
        rand() * 2.5,
        rand() > 0.5 ? "#00554b13" : "#efffea20",
      );
    const veil = surface(w, Math.ceil(h * 0.32));
    for (let i = 0; i < 245; i++) {
      veil.save();
      veil.translate(rand() * w, (0.09 + rand() * 0.14) * h);
      veil.scale(1, 0.028 + rand() * 0.09);
      halo(veil, 0, 0, rand() * w * 0.3, "#8bffcc20");
      veil.restore();
    }
    const dust = Array.from({ length: Math.min(160, w / 6) }, () => [
      rand(),
      rand(),
      rand(),
      rand() * TAU,
    ]);
    const cut = surface(w, h);
    return (c, t) => {
      c.clearRect(0, 0, w, h);
      const pop = ease(t / 1.45);
      const x = w * 0.5,
        y = h * 0.46,
        r = unit * (0.145 + 0.026 * (1 - pop));
      const cy = y - unit * 0.087 + (1 - pop) * unit * 0.37;
      const split = fade(t, 3.02, 3.95);
      if (t < 3.02 || !cut.hasFrame) {
        c.drawImage(sky.canvas, 0, 0);
        halo(c, x, cy, unit * 0.58, "#53fcad66");
        c.drawImage(moon.canvas, x - r, cy - r, r * 2, r * 2);
        for (let i = 0; i < 5; i++) {
          const depth = (i + 1) / 5;
          const scale = 1 + depth * (0.19 * (1 - pop) + 0.045 * (3.02 - t));
          const off = h * 0.08 * (1 - pop) * depth;
          c.drawImage(
            layers[i],
            x * (1 - scale),
            h * (1 - scale) * 0.75 + off,
            w * scale,
            h * scale,
          );
          if (i < 4) {
            c.globalAlpha = [0.26, 0.23, 0.13, 0.09][i];
            c.drawImage(
              veil.canvas,
              -w * 0.21 + t * w * 0.017,
              h * (0.41 + i * 0.075),
              w * 1.34,
              h * 0.32,
            );
            c.globalAlpha = 1;
          }
        }
        const shade = c.createRadialGradient(
          x,
          y,
          unit * 0.14,
          x,
          y,
          Math.hypot(x, h * 0.54),
        );
        shade.addColorStop(0, "transparent");
        shade.addColorStop(1, "#000605e6");
        c.fillStyle = shade;
        c.fillRect(0, 0, w, h);
        // Distant flock, with independently phased wing beats.
        c.lineCap = "round";
        for (let i = 0; i < 8; i++) {
          const bx = x + unit * (0.11 + i * 0.034 - t * 0.046);
          const by = cy - unit * (0.04 + sin(7 * i) * 0.023 + i * 0.005);
          const a = sin(i * 7 + t * 8) * 0.004 * unit;
          c.strokeStyle = "#06211e";
          c.lineWidth = unit * 0.0017;
          c.beginPath();
          c.moveTo(bx - unit * 0.009, by + a);
          c.quadraticCurveTo(bx - unit * 0.004, by - 2, bx, by + 1);
          c.quadraticCurveTo(
            bx + unit * 0.003,
            by - 2,
            bx + unit * 0.009,
            by + a,
          );
          c.stroke();
        }
        for (const [u, v, z, f] of dust) {
          const px = w * ((u + 0.028 * t * z + 0.012 * sin(f + t) + 1) % 1),
            py = h * ((v - 0.09 * t * (z + 0.18) + 1) % 1);
          c.globalAlpha = (0.42 + 0.36 * sin(f + 4 * t)) * z;
          if (z > 0.73) halo(c, px, py, 12 * z, "#46ffba99");
          line(c, px, py, px + z * 3, py - z * 5, "#b1ffdc", z * 2);
        }
        c.globalAlpha = 1;
        // Brushed ink orbit and the same hand-cut mark used in the header.
        const ink = fade(t, 0.28, 1.26);
        if (ink) {
          c.save();
          c.translate(x, cy);
          c.scale(r / 140, r / 140);
          const rnd = random(33);
          for (let k = 0; k < 66; k++) {
            const start = -1.38 + rnd() * 0.18;
            const sweep = ink * (5.55 + 0.64 * rnd());
            c.beginPath();
            for (let i = 0; i <= 76; i++) {
              const a = start + (sweep * i) / 76;
              const radius =
                112 + 12 * sin(k * 3.3) * (1 - i / 81) + rnd() * 2.9;
              c.lineTo(cos(a) * radius, sin(a) * radius);
            }
            c.strokeStyle = "#061915" + (k % 7 ? "82" : "30");
            c.lineWidth = 0.6 + rnd() * 1.8;
            c.stroke();
          }
          c.globalAlpha = fade(t, 0.55, 0.92);
          c.translate(-65, -65);
          c.scale(2.28, 2.28);
          c.fillStyle = "#041914";
          c.fill(
            new Path2D(
              "M9 6H55L44 16H3ZM43 18L16 44H4L31 18ZM13 47H50L45 55H3Z",
            ),
          );
          c.fill(new Path2D("M0 33L50 23L4 37Z"));
          c.restore();
        }
        const strength = fade(t, 0.45, 1.24);
        const fadeOut = c.createLinearGradient(
          0,
          cy + r * 0.8,
          0,
          cy + unit * 0.45,
        );
        fadeOut.addColorStop(0, "#030f0d00");
        fadeOut.addColorStop(0.52, "#031310d9");
        fadeOut.addColorStop(1, "transparent");
        c.fillStyle = fadeOut;
        c.fillRect(0, 0, w, h);
        function tracked(str, base, size, tracking, weight, color) {
          c.font = weight + " " + size + "px Arial, sans-serif";
          let left =
            x -
            ([...str].reduce((s, a) => s + c.measureText(a).width, 0) +
              (str.length - 1) * tracking) /
              2;
          c.fillStyle = color;
          for (const a of str) {
            c.fillText(a, left, base);
            left += c.measureText(a).width + tracking;
          }
        }
        c.globalAlpha = strength;
        const base = y + unit * (0.223 + (1 - strength) * 0.05);
        tracked(
          "ZORO",
          base,
          unit * 0.116,
          unit * (0.022 + 0.046 * (1 - strength)),
          900,
          "#f2fff9",
        );
        c.globalAlpha = fade(t, 0.83, 1.38);
        tracked(
          "CRYPTO MARKET INTELLIGENCE",
          base + unit * 0.055,
          unit * 0.017,
          unit * 0.0054,
          600,
          "#a5f7ce",
        );
        c.globalAlpha = 1;
        // Perspective blade and scattering jade sparks.
        blade(c, t, w, h, unit);
        if (t >= 2.96) {
          cut.drawImage(c.canvas, 0, 0);
          cut.hasFrame = true;
        }
      }
      if (split) {
        c.clearRect(0, 0, w, h);
        for (const k of [-1, 1]) {
          c.save();
          c.translate(-k * split * w * 0.06, k * split * (h * 0.78 + w * 0.18));
          c.translate(x, h * 0.5);
          c.rotate(k * split * 0.074);
          c.translate(-x, -h * 0.5);
          c.beginPath();
          c.moveTo(0, h * 0.5 + w * 0.11);
          c.lineTo(w, h * 0.5 - w * 0.11);
          c.lineTo(w, h * 0.5 + k * h);
          c.lineTo(0, h * 0.5 + k * h);
          c.closePath();
          c.clip();
          c.drawImage(cut.canvas, 0, 0);
          line(c, 0, h * 0.5 + w * 0.11, w, h * 0.5 - w * 0.11, "#baffdc", 6);
          c.restore();
        }
      }
    };
  }

  function blade(c, t, w, h, unit) {
    if (t < 1.1) return;
    const draw = ease((t - 1.1) / 0.62),
      windup = fade(t, 2.04, 2.34),
      sweep = fade(t, 2.34, 2.94);
    const s = Math.min(w / 1190, h / 710);
    c.save();
    c.translate(w / 2, h / 2);
    c.rotate(-Math.atan(0.22));
    const extent = Math.hypot(w, h);
    const start = 2.34;
    if (t > start) {
      const u = clamp((sweep * (extent + 995 * s)) / extent);
      const head = -extent / 2 + extent * u;
      const laser = c.createLinearGradient(0, -unit * 0.06, 0, unit * 0.06);
      for (const [i, v] of [
        [0, "#07ff9900"],
        [0.44, "#0ff79877"],
        [0.5, "#e7fff5"],
        [0.56, "#0ff79877"],
        [1, "#07ff9900"],
      ])
        laser.addColorStop(i, v);
      c.fillStyle = laser;
      c.fillRect(-extent / 2, -unit * 0.06, u * extent, unit * 0.12);
      line(c, -extent / 2, 0, head, 0, "#edfff6", Math.max(2, unit * 0.004));
      halo(c, head, 0, unit * 0.24, "#5affc8dc");
      const rand = random(709);
      for (let j = 0; j < 170; j++) {
        const x = (rand() - 0.5) * extent;
        const age = t - start - (x / extent + 0.5) * 0.34;
        const vx = unit * (0.02 + rand() * 0.44),
          vy = unit * (rand() - 0.5) * 1.23;
        if (age < 0 || x > head) continue;
        const a = x + vx * age,
          b = vy * age + unit * 0.38 * age * age;
        c.globalAlpha = clamp(1 - age * 1.6);
        line(
          c,
          a,
          b,
          a + vx * 0.015,
          b + vy * 0.015,
          j % 3 ? "#91ffe4" : "#ffdd90",
          1 + (j % 3),
        );
      }
      c.globalAlpha = 1;
    }
    c.restore();
    if (sweep >= 1) return;
    c.save();
    // Draw back, then align the steel tip with the moving front of the cut.
    c.translate(w * 0.5, h * 0.5 + (1 - windup) * 0.296 * unit);
    c.rotate(-0.025 * (1 - draw) - Math.atan(0.22) * windup);
    c.translate(
      -(1 - draw) * w * 1.25 -
        (extent / 2 + 483 * s) * windup +
        (extent + 995 * s) * sweep,
      36 * s * windup,
    );
    c.scale(s, s);
    const metal = (a, b, colors) => {
      const g = c.createLinearGradient(0, a, 0, b);
      colors.forEach((v, i) => g.addColorStop(i / (colors.length - 1), v));
      return g;
    };
    const brass = metal(-17, 17, [
      "#5b3421",
      "#f6d998",
      "#9c713f",
      "#4c361f",
      "#efce87",
    ]);
    c.fillStyle = metal(-13, 13, [
      "#56706a",
      "#142b2a",
      "#071211",
      "#020707",
      "#344a42",
    ]);
    c.fillRect(-477, -12, 218, 24);
    for (let j = 0; j < 15; j++) {
      const x = -464 + 13.25 * j;
      line(c, x - 6, -11, x + 6, 11, "#55766c", 3);
      line(c, x + 6, -11, x - 6, 11, "#426458", 3);
      line(c, x, -3, x, 3, "#d9be78", 2);
    }
    c.fillStyle = brass;
    c.fillRect(-480, -13, 11, 26);
    c.fillRect(-270, -13, 37, 26);
    c.fillStyle = "#071a19";
    c.strokeStyle = brass;
    c.lineWidth = 3.6;
    c.beginPath();
    c.ellipse(-258, 0, 9, 43, 0, 0, TAU);
    c.fill();
    c.stroke();
    for (const y of [-30, -20, 20, 30]) disc(c, -258, y, 2.8, "#dcb774");
    const profile = new Path2D(
      "M-234 -11 Q230 -6 483 -36 Q462 -17 438 -11 Q182 17 -234 11Z",
    );
    c.fillStyle = metal(-35, 13, [
      "#7effc5",
      "#effff5",
      "#416963",
      "#152828",
      "#9bbcb7",
      "#325045",
      "#e1fff3",
    ]);
    c.fill(profile);
    c.save();
    c.clip(profile);
    c.fillStyle = "#0a211e99";
    c.fill(new Path2D("M-235 -15 L490 -48 L489 -33 Q196 6 -235 -3Z"));
    c.lineWidth = 1.4;
    c.strokeStyle = "#e2fff9ac";
    c.beginPath();
    for (let j = 0; j < 689; j += 2)
      c.lineTo(j - 234, 6 - 21 * (j / 690) ** 2 + 1.5 * sin(j * 0.14));
    c.stroke();
    const glint = (t - 1.48) * 1270 - 265;
    const glow = c.createLinearGradient(glint - 56, -6, glint + 56, 17);
    glow.addColorStop(0, "#ffffff00");
    glow.addColorStop(0.52, "white");
    glow.addColorStop(1, "#ffffff00");
    c.fillStyle = glow;
    c.fillRect(-236, -42, 730, 60);
    c.restore();
    c.strokeStyle = "#c2ffed";
    c.lineWidth = 1.5;
    c.stroke(profile);
    if (glint >= -235 && glint < 480) {
      const y = 4 - 20 * ((glint + 235) / 715) ** 2;
      halo(c, glint, y, 60, "#aaffeaeb");
      line(c, glint - 42, y, glint + 42, y, "#ffffffba", 2);
      line(c, glint + 6, y - 27, glint - 6, y + 27, "#ffffffba", 1.2);
    }
    c.restore();
  }

  // A Space can embed the app in an iframe as tall as the entire dashboard.
  // Use the intersection with the outer screen, even across different origins.
  const probe = doc.createElement("div");
  probe.setAttribute("aria-hidden", "true");
  probe.style.cssText =
    "position:fixed;inset:0;pointer-events:none;visibility:hidden";
  doc.body.append(probe);
  let observer,
    session,
    pending = !motion.matches;
  function measure(rect) {
    const width = Math.floor(rect.width),
      height = Math.floor(rect.height);
    if (!width || !height) return;
    if (height >= 160 && (rect.top < 1 || !root.dataset.zoroHeight)) {
      root.style.setProperty("--zoro-screen", height + "px");
      root.dataset.zoroHeight =
        height < 600 ? "short" : height < 785 ? "compact" : "tall";
    }
    // Avoid starting in a hidden tab or the tiny initial loading frame.
    if (
      pending &&
      !doc.hidden &&
      height >= Math.min(210, innerHeight) &&
      width >= 220
    ) {
      pending = false;
      play(rect);
    }
    session?.fit(rect);
  }
  function refresh() {
    if (observer) {
      observer.unobserve(probe);
      observer.observe(probe);
    } else {
      measure(probe.getBoundingClientRect());
    }
  }
  function play(rect) {
    if (session) return;
    const dialog = doc.createElement("dialog");
    dialog.id = "zoro-cinema";
    dialog.setAttribute("aria-label", "ZORO opening animation");
    const canvas = doc.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    const skip = doc.createElement("button");
    skip.type = "button";
    skip.textContent = "Skip intro  ↗";
    dialog.append(canvas, skip);
    doc.body.append(dialog);
    let timer, frame, paint, started, sample, size;
    const finish = () => {
      clearTimeout(timer);
      clearInterval(sample);
      cancelAnimationFrame(frame);
      motion.removeEventListener("change", finish);
      if (dialog.open) dialog.close();
      dialog.remove();
      session = null;
    };
    function fit(box) {
      const width = Math.floor(box.width),
        height = Math.floor(box.height);
      dialog.style.top = Math.ceil(box.top) + "px";
      dialog.style.left = Math.ceil(box.left) + "px";
      dialog.style.width = width + "px";
      dialog.style.height = height + "px";
      const key = width + "x" + height;
      if (key === size) return;
      size = key;
      const density = Math.min(
        devicePixelRatio || 1,
        2,
        1580 / width,
        1450 / height,
      );
      canvas.width = Math.max(1, Math.round(width * density));
      canvas.height = Math.max(1, Math.round(height * density));
      paint = getScene(canvas.width, canvas.height);
    }
    function tick(now) {
      started ??= now;
      const t = (now - started) / 1000;
      if (t >= 3.95) return finish();
      paint(canvas.getContext("2d"), t);
      frame = requestAnimationFrame(tick);
    }
    try {
      timer = setTimeout(finish, 4800);
      skip.onclick = finish;
      dialog.oncancel = finish;
      session = { fit };
      // Size before opening. Browser focus on Skip must not scroll the parent.
      fit(rect);
      paint(canvas.getContext("2d"), 0);
      dialog.showModal();
      motion.addEventListener("change", finish);
      // Scrolling the host may change the visible offset without changing area.
      if (window !== window.top) sample = setInterval(refresh, 140);
      frame = requestAnimationFrame(tick);
    } catch {
      finish();
    }
  }
  doc.addEventListener("click", (e) => {
    if (!e.target.closest?.(".zoro-replay") || session) return;
    pending = true;
    refresh();
  });
  if ("IntersectionObserver" in window) {
    observer = new IntersectionObserver(
      ([entry]) => measure(entry.intersectionRect),
      {
        threshold: Array.from({ length: 201 }, (_, i) => i / 200),
      },
    );
  }
  doc.addEventListener("visibilitychange", refresh);
  window.addEventListener("resize", refresh);
  refresh();
})();
