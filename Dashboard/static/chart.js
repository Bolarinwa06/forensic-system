/**
 * forensic_charts.js
 * ------------------
 * Renders two Chart.js charts on the forensic dashboard:
 *   1. Attack Frequency Over Time  (bar chart)
 *   2. Prediction Confidence Levels (line chart)
 *
 * Dynamic data is injected by Flask / Streamlit via hidden <script> tags:
 *   <script id="attackData"     type="application/json">{{ attack_data     | tojson }}</script>
 *   <script id="confidenceData" type="application/json">{{ confidence_data | tojson }}</script>
 *
 * Each data object must follow the shape:
 *   { "labels": [...], "values": [...] }
 */

(function () {
  "use strict";

  /* -------------------------------------------------------------------------
   * 1.  Read data injected by Flask / Streamlit
   * ---------------------------------------------------------------------- */

  var attackData     = JSON.parse(document.getElementById("attackData").textContent);
  var confidenceData = JSON.parse(document.getElementById("confidenceData").textContent);

  /* -------------------------------------------------------------------------
   * 2.  Shared neon forensic palette
   * ---------------------------------------------------------------------- */

  var COLORS = {
    neonCyan:        "#00f5ff",
    neonGreen:       "#39ff14",
    neonRed:         "#ff2d55",
    neonAmber:       "#ffb300",
    neonPurple:      "#bf5fff",
    darkBg:          "#0a0e1a",
    gridLine:        "rgba(0, 245, 255, 0.08)",
    tickColor:       "rgba(0, 245, 255, 0.55)",
    tooltipBg:       "rgba(5, 15, 35, 0.92)",
    tooltipBorder:   "#00f5ff",
  };

  /* -------------------------------------------------------------------------
   * 3.  Shared Chart.js defaults
   * ---------------------------------------------------------------------- */

  Chart.defaults.color          = COLORS.tickColor;
  Chart.defaults.font.family    = "'Share Tech Mono', 'Courier New', monospace";
  Chart.defaults.font.size      = 11;

  /* -------------------------------------------------------------------------
   * 4.  Helper: neon glow gradient fill (for bar / line backgrounds)
   * ---------------------------------------------------------------------- */

  function makeGradient(ctx, color, alpha1, alpha2) {
    var gradient = ctx.createLinearGradient(0, 0, 0, ctx.canvas.height);
    gradient.addColorStop(0,   hexToRgba(color, alpha1));
    gradient.addColorStop(1,   hexToRgba(color, alpha2));
    return gradient;
  }

  function hexToRgba(hex, alpha) {
    var r = parseInt(hex.slice(1, 3), 16);
    var g = parseInt(hex.slice(3, 5), 16);
    var b = parseInt(hex.slice(5, 7), 16);
    return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
  }

  /* -------------------------------------------------------------------------
   * 5.  Shared tooltip configuration
   * ---------------------------------------------------------------------- */

  var sharedTooltip = {
    backgroundColor:  COLORS.tooltipBg,
    borderColor:      COLORS.tooltipBorder,
    borderWidth:      1,
    titleColor:       COLORS.neonCyan,
    bodyColor:        "#e0e0e0",
    padding:          12,
    cornerRadius:     4,
    titleFont:        { family: "'Share Tech Mono', monospace", size: 12, weight: "bold" },
    bodyFont:         { family: "'Share Tech Mono', monospace", size: 11 },
    displayColors:    true,
    boxWidth:         10,
    boxHeight:        10,
  };

  /* -------------------------------------------------------------------------
   * 6.  Shared scales configuration
   * ---------------------------------------------------------------------- */

  function makeScales(yLabel, xLabel) {
    return {
      x: {
        title: {
          display:   true,
          text:      xLabel || "",
          color:     COLORS.neonCyan,
          font:      { size: 11, weight: "bold" },
          padding:   { top: 8 },
        },
        ticks:  { color: COLORS.tickColor, maxRotation: 45 },
        grid:   { color: COLORS.gridLine, drawBorder: false },
        border: { color: COLORS.gridLine },
      },
      y: {
        title: {
          display: true,
          text:    yLabel || "",
          color:   COLORS.neonCyan,
          font:    { size: 11, weight: "bold" },
          padding: { bottom: 8 },
        },
        ticks:  { color: COLORS.tickColor },
        grid:   { color: COLORS.gridLine, drawBorder: false },
        border: { color: COLORS.gridLine },
        beginAtZero: true,
      },
    };
  }

  /* -------------------------------------------------------------------------
   * 7.  Chart 1 — Attack Frequency Over Time  (bar chart)
   * ---------------------------------------------------------------------- */

  var barCanvas = document.getElementById("attackChart");
  if (!barCanvas) {
    console.error("[forensic_charts] Canvas #attackChart not found.");
  } else {
    var barCtx = barCanvas.getContext("2d");

    var barGradient = makeGradient(barCtx, COLORS.neonRed, 0.85, 0.20);

    new Chart(barCtx, {
      type: "bar",
      data: {
        labels: attackData.labels,
        datasets: [{
          label:            "Attack Count",
          data:             attackData.values,
          backgroundColor:  barGradient,
          borderColor:      COLORS.neonRed,
          borderWidth:      1.5,
          borderRadius:     3,
          borderSkipped:    false,
          hoverBackgroundColor: hexToRgba(COLORS.neonRed, 0.95),
          hoverBorderColor:     "#ffffff",
          hoverBorderWidth:     2,
        }],
      },
      options: {
        responsive:          true,
        maintainAspectRatio: true,
        animation: {
          duration: 900,
          easing:   "easeOutQuart",
        },
        plugins: {
          legend: {
            display:  true,
            position: "top",
            labels: {
              color:     COLORS.neonCyan,
              boxWidth:  12,
              boxHeight: 12,
              padding:   16,
              font:      { size: 11 },
            },
          },
          tooltip: sharedTooltip,
          title: {
            display:  false,
          },
        },
        scales: makeScales("Number of Attacks", "Time Period"),
      },
    });
  }

  /* -------------------------------------------------------------------------
   * 8.  Chart 2 — Prediction Confidence Levels  (line chart)
   * ---------------------------------------------------------------------- */

  var lineCanvas = document.getElementById("confidenceChart");
  if (!lineCanvas) {
    console.error("[forensic_charts] Canvas #confidenceChart not found.");
  } else {
    var lineCtx = lineCanvas.getContext("2d");

    var lineGradient = makeGradient(lineCtx, COLORS.neonCyan, 0.35, 0.02);

    new Chart(lineCtx, {
      type: "line",
      data: {
        labels: confidenceData.labels,
        datasets: [{
          label:            "Confidence (%)",
          data:             confidenceData.values,
          borderColor:      COLORS.neonCyan,
          borderWidth:      2.5,
          backgroundColor:  lineGradient,
          fill:             true,
          tension:          0.42,           // smooth bezier curve
          pointRadius:      5,
          pointHoverRadius: 8,
          pointBackgroundColor: COLORS.darkBg,
          pointBorderColor:     COLORS.neonCyan,
          pointBorderWidth:     2,
          pointHoverBackgroundColor: COLORS.neonCyan,
          pointHoverBorderColor:     "#ffffff",
          pointHoverBorderWidth:     2,
        },
        {
          // Reference line at 50 % confidence threshold
          label:       "Threshold (50%)",
          data:        confidenceData.labels.map(function () { return 50; }),
          borderColor: hexToRgba(COLORS.neonAmber, 0.60),
          borderWidth: 1.5,
          borderDash:  [6, 4],
          fill:        false,
          tension:     0,
          pointRadius: 0,
          pointHoverRadius: 0,
        }],
      },
      options: {
        responsive:          true,
        maintainAspectRatio: true,
        animation: {
          duration: 1100,
          easing:   "easeInOutSine",
        },
        interaction: {
          mode:         "index",
          intersect:    false,
        },
        plugins: {
          legend: {
            display:  true,
            position: "top",
            labels: {
              color:     COLORS.neonCyan,
              boxWidth:  12,
              boxHeight: 12,
              padding:   16,
              font:      { size: 11 },
              filter: function (item) {
                return item.text !== "";
              },
            },
          },
          tooltip: Object.assign({}, sharedTooltip, {
            callbacks: {
              label: function (context) {
                var val = context.parsed.y;
                return " " + context.dataset.label + ": " + val.toFixed(1) + "%";
              },
            },
          }),
        },
        scales: makeScales("Confidence (%)", "Evidence Sample"),
      },
    });
  }

})();