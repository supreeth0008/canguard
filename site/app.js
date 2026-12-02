/*
 * app.js - the demo page. All model maths lives in detector.js; this file only
 * touches the DOM.
 */

(function () {
    "use strict";

    var detector = createDetector(MODEL);

    var SIGNALS = [
        { key: "rpm",      label: "Engine RPM",       short: "RPM", min: 600,  max: 4500, step: 1,    unit: "rpm",  dec: 0 },
        { key: "speed",    label: "Vehicle speed",    short: "SPD", min: 0,    max: 220,  step: 1,    unit: "km/h", dec: 0 },
        { key: "coolant",  label: "Coolant temp",     short: "CLT", min: 60,   max: 120,  step: 0.1,  unit: "°C",   dec: 1 },
        { key: "volt",     label: "Battery voltage",  short: "BAT", min: 10.5, max: 15.5, step: 0.01, unit: "V",    dec: 2 },
        { key: "throttle", label: "Throttle",         short: "THR", min: 0,    max: 100,  step: 0.1,  unit: "%",    dec: 1 }
    ];

    var PRESETS = [
        { name: "Healthy cruise",      values: [1855, 51, 86, 13.70, 30] },
        { name: "Coolant drift",       values: [1855, 51, 96, 13.70, 30] },
        { name: "Rail sag under load", values: [2800, 60, 88, 12.70, 55] },
        { name: "Implausible speed",   values: [1200, 130, 86, 13.70, 30] }
    ];

    var values = PRESETS[0].values.slice();
    var threshold = 0.5;
    var lastResult = null;
    var frames = null;          /* data/test.csv, fetched at run time */

    var slidersEl = document.getElementById("sliders");
    var presetsEl = document.getElementById("presets");
    var zscoresEl = document.getElementById("zscores");
    var pvalEl = document.getElementById("pval");
    var verdictEl = document.getElementById("verdict");
    var meterEl = document.getElementById("meterFill");

    var el = {};
    SIGNALS.forEach(function (sig, i) {
        var row = document.createElement("div");
        row.className = "slider";

        var top = document.createElement("div");
        top.className = "top";
        var lab = document.createElement("label");
        lab.setAttribute("for", "s" + i);
        lab.textContent = sig.label;
        var val = document.createElement("span");
        val.className = "val";
        top.appendChild(lab);
        top.appendChild(val);

        var input = document.createElement("input");
        input.type = "range";
        input.id = "s" + i;
        input.min = sig.min;
        input.max = sig.max;
        input.step = sig.step;
        input.value = values[i];
        input.addEventListener("input", function () {
            values[i] = parseFloat(input.value);
            render();
        });

        row.appendChild(top);
        row.appendChild(input);
        slidersEl.appendChild(row);
        el[sig.key] = { input: input, val: val };
    });

    PRESETS.forEach(function (p) {
        var b = document.createElement("button");
        b.className = "preset";
        b.type = "button";
        b.textContent = p.name;
        b.addEventListener("click", function () {
            values = p.values.slice();
            SIGNALS.forEach(function (sig, i) { el[sig.key].input.value = values[i]; });
            render();
        });
        presetsEl.appendChild(b);
    });

    SIGNALS.forEach(function (sig) {
        var z = document.createElement("div");
        z.className = "z";
        var b = document.createElement("b");
        b.id = "z-" + sig.key;
        var s = document.createElement("span");
        s.textContent = sig.short;
        z.appendChild(b);
        z.appendChild(s);
        zscoresEl.appendChild(z);
    });

    function fmt(x, dec) {
        return x.toFixed(dec);
    }

    function render() {
        var out = detector.predict(values);
        var p = out.p;

        SIGNALS.forEach(function (sig, i) {
            el[sig.key].val.textContent = fmt(values[i], sig.dec) + " " + sig.unit;
        });

        var txt;
        if (p < 0.0001) txt = "<0.0001";
        else if (p > 0.9999) txt = ">0.9999";
        else txt = p.toFixed(4);
        pvalEl.textContent = txt;

        var flagged = p >= threshold;
        verdictEl.textContent = flagged ? "alert" : "pass";
        verdictEl.className = "pill " + (flagged ? "bad" : "ok");

        meterEl.style.width = Math.max(0.6, p * 100) + "%";
        meterEl.style.background = flagged ? "var(--bad)" : "var(--ok)";

        SIGNALS.forEach(function (sig, i) {
            var zEl = document.getElementById("z-" + sig.key);
            var z = out.z[i];
            if (Math.abs(z) < 0.05) z = 0;          /* avoid "-0.0" near the fleet average */
            zEl.textContent = (z > 0 ? "+" : "") + z.toFixed(1);
            zEl.style.color = Math.abs(z) > 2 ? "var(--text)" : "var(--muted)";
        });
    }

    /* ---- evaluation ---- */

    var mAcc = document.getElementById("mAcc");
    var mPrec = document.getElementById("mPrec");
    var mRec = document.getElementById("mRec");
    var mF1 = document.getElementById("mF1");
    var cTP = document.getElementById("cTP");
    var cFP = document.getElementById("cFP");
    var cFN = document.getElementById("cFN");
    var cTN = document.getElementById("cTN");
    var thrEl = document.getElementById("thr");
    var thrValEl = document.getElementById("thrVal");
    var spreadBar = document.getElementById("spreadBar");
    var spreadText = document.getElementById("spreadText");
    var runBtn = document.getElementById("runBtn");

    /* Split the held-out CSV the same way the C parser does: skip the header,
     * keep rows of six numeric fields, first five are signals, sixth is label. */
    function parseCsv(text) {
        var out = [];
        var lines = text.split(/\r?\n/);
        for (var i = 1; i < lines.length; i++) {
            if (!lines[i]) continue;
            var parts = lines[i].split(",");
            if (parts.length < 6) continue;
            var row = [];
            for (var c = 0; c < 6; c++) row.push(parseFloat(parts[c]));
            var bad = row.some(function (v) { return isNaN(v); });
            if (bad) continue;
            out.push(row);
        }
        return out;
    }

    function loadFrames() {
        runBtn.textContent = "Loading data/test.csv…";
        fetch("data/test.csv")
            .then(function (r) {
                if (!r.ok) throw new Error("HTTP " + r.status);
                return r.text();
            })
            .then(function (text) {
                frames = parseCsv(text);
                if (!frames.length) throw new Error("no data rows");
                evaluate();
            })
            .catch(function (err) {
                runBtn.textContent = "Retry: load data/test.csv";
                spreadText.textContent = "Could not load data/test.csv (" + err.message +
                    "). Run this page from a server, or from the repo root so the data/ folder is reachable.";
            });
    }

    function evaluate() {
        if (!frames) { loadFrames(); return; }
        var r = detector.evaluate(frames, threshold);
        lastResult = r;

        mAcc.textContent = r.accuracy.toFixed(2) + "%";
        mPrec.textContent = r.precision.toFixed(2) + "%";
        mRec.textContent = r.recall.toFixed(2) + "%";
        mF1.textContent = r.f1.toFixed(2) + "%";

        cTP.textContent = r.tp;
        cFP.textContent = r.fp;
        cFN.textContent = r.fn;
        cTN.textContent = r.tn;

        var total = r.total || 1;
        var segs = [
            { n: r.spread.cold, c: "#37d39b" },
            { n: r.spread.low,  c: "#c9b45a" },
            { n: r.spread.warm, c: "#c98a5a" },
            { n: r.spread.hot,  c: "#ff5f5f" }
        ];
        spreadBar.innerHTML = "";
        segs.forEach(function (s) {
            var i = document.createElement("i");
            i.style.width = (100 * s.n / total) + "%";
            i.style.background = s.c;
            i.title = s.n + " frames";
            spreadBar.appendChild(i);
        });

        spreadText.textContent =
            "p<0.01: " + r.spread.cold +
            "  ·  0.01–0.50: " + r.spread.low +
            "  ·  0.50–0.99: " + r.spread.warm +
            "  ·  p>0.99: " + r.spread.hot;

        runBtn.textContent = "Re-run all " + total + " frames";
    }

    thrEl.addEventListener("input", function () {
        threshold = parseFloat(thrEl.value);
        thrValEl.textContent = threshold.toFixed(2);
        evaluate();
        render();
    });

    runBtn.addEventListener("click", function () {
        if (frames) evaluate();
        else loadFrames();
    });

    render();
    loadFrames();
})();
