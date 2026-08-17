import { app } from "../../../scripts/app.js";

const MIN_SPEED = 0.25;
const MAX_SPEED = 4.0;
const EPSILON = 0.001;
const DEFAULT_POINTS = [[0, 1], [1, 1]];
const SPEED_PRESETS = {
    "constant 1x": [[0, 1], [1, 1]],
    "ease in": [[0, 0.5], [0.25, 0.65], [0.6, 1.2], [1, 2]],
    "ease out": [[0, 2], [0.4, 1.2], [0.75, 0.65], [1, 0.5]],
    "ease in + out": [[0, 0.5], [0.2, 0.8], [0.5, 1.6], [0.8, 0.8], [1, 0.5]],
    "slow middle": [[0, 1.35], [0.2, 1], [0.5, 0.45], [0.8, 1], [1, 1.35]],
    "fast middle": [[0, 0.75], [0.2, 1], [0.5, 2], [0.8, 1], [1, 0.75]],
};

function clamp(value, minimum, maximum) {
    return Math.min(Math.max(value, minimum), maximum);
}

function clonePoints(points) {
    return points.map((point) => [point[0], point[1]]);
}

function presetPoints(name) {
    return clonePoints(SPEED_PRESETS[name] || DEFAULT_POINTS);
}

function parsePoints(value) {
    try {
        const decoded = JSON.parse(value);
        if (!Array.isArray(decoded) || decoded.length < 2) {
            return clonePoints(DEFAULT_POINTS);
        }
        const points = decoded
            .map((point) => [Number(point[0]), Number(point[1])])
            .filter((point) => Number.isFinite(point[0]) && Number.isFinite(point[1]))
            .sort((left, right) => left[0] - right[0]);
        if (points.length < 2) {
            return clonePoints(DEFAULT_POINTS);
        }
        points[0][0] = 0;
        points[points.length - 1][0] = 1;
        points.forEach((point) => {
            point[1] = clamp(point[1], MIN_SPEED, MAX_SPEED);
        });
        for (let index = 1; index < points.length - 1; index += 1) {
            points[index][0] = clamp(
                points[index][0],
                points[index - 1][0] + EPSILON,
                points[index + 1][0] - EPSILON,
            );
        }
        return points;
    } catch (_error) {
        return clonePoints(DEFAULT_POINTS);
    }
}

function serializePoints(points) {
    return JSON.stringify(
        points.map((point) => point.map((value) => Number(value.toFixed(6)))),
    );
}

function speedToNormalized(speed) {
    const minimum = Math.log2(MIN_SPEED);
    const maximum = Math.log2(MAX_SPEED);
    return (Math.log2(clamp(speed, MIN_SPEED, MAX_SPEED)) - minimum) / (maximum - minimum);
}

function normalizedToSpeed(value) {
    const minimum = Math.log2(MIN_SPEED);
    const maximum = Math.log2(MAX_SPEED);
    return 2 ** (minimum + clamp(value, 0, 1) * (maximum - minimum));
}

function speedTangents(points) {
    const tangents = new Array(points.length).fill(0);
    if (points.length < 2) {
        return tangents;
    }
    tangents[0] = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0]);
    const last = points.length - 1;
    tangents[last] = (points[last][1] - points[last - 1][1]) / (points[last][0] - points[last - 1][0]);
    for (let index = 1; index < last; index += 1) {
        tangents[index] = (
            (points[index + 1][1] - points[index - 1][1])
            / (points[index + 1][0] - points[index - 1][0])
        );
    }
    return tangents;
}

function evaluateSpeed(points, x, smooth) {
    const tangents = smooth ? speedTangents(points) : null;
    for (let index = 0; index < points.length - 1; index += 1) {
        const left = points[index];
        const right = points[index + 1];
        if (x <= right[0]) {
            const width = right[0] - left[0];
            const amount = width === 0 ? 0 : (x - left[0]) / width;
            if (!smooth) {
                return left[1] + (right[1] - left[1]) * amount;
            }
            const amount2 = amount * amount;
            const amount3 = amount2 * amount;
            const value =
                (2 * amount3 - 3 * amount2 + 1) * left[1]
                + (amount3 - 2 * amount2 + amount) * width * tangents[index]
                + (-2 * amount3 + 3 * amount2) * right[1]
                + (amount3 - amount2) * width * tangents[index + 1];
            return clamp(value, Math.min(left[1], right[1]), Math.max(left[1], right[1]));
        }
    }
    return points[points.length - 1][1];
}

function durationRatio(points, smooth) {
    const steps = 1024;
    let total = 0;
    let previous = 1 / evaluateSpeed(points, 0, smooth);
    for (let index = 1; index <= steps; index += 1) {
        const current = 1 / evaluateSpeed(points, index / steps, smooth);
        total += (previous + current) * 0.5 / steps;
        previous = current;
    }
    return total;
}

function button(label, action, primary = false) {
    const element = document.createElement("button");
    element.textContent = label;
    element.type = "button";
    element.style.cssText = [
        "border:1px solid #555",
        "border-radius:4px",
        "padding:7px 13px",
        `background:${primary ? "#3f77d3" : "#2a2a2a"}`,
        "color:#fff",
        "cursor:pointer",
        "font:13px sans-serif",
    ].join(";");
    element.addEventListener("click", action);
    return element;
}

function setWidgetValue(widget, value) {
    if (!widget) {
        return;
    }
    widget.value = value;
    widget.callback?.(value);
}

function openSpeedEditor(node, pointWidget, presetWidget) {
    const selectedPreset = presetWidget?.value || "custom";
    let points = selectedPreset === "custom"
        ? parsePoints(pointWidget.value)
        : presetPoints(selectedPreset);
    let selectedIndex = -1;
    let draggingIndex = -1;

    const overlay = document.createElement("div");
    overlay.style.cssText = [
        "position:fixed",
        "inset:0",
        "z-index:100000",
        "display:flex",
        "align-items:center",
        "justify-content:center",
        "background:rgba(0,0,0,.68)",
    ].join(";");

    const panel = document.createElement("div");
    panel.style.cssText = [
        "width:min(860px,calc(100vw - 32px))",
        "background:#1d1d1d",
        "border:1px solid #555",
        "border-radius:7px",
        "box-shadow:0 16px 48px rgba(0,0,0,.5)",
        "padding:16px",
        "color:#ddd",
        "font:13px sans-serif",
    ].join(";");

    const heading = document.createElement("div");
    heading.textContent = "Playback Speed Curve";
    heading.style.cssText = "font-size:16px;font-weight:600;margin-bottom:4px";
    panel.appendChild(heading);

    const instructions = document.createElement("div");
    instructions.textContent = "Source progress runs left to right. The center line is 1x. Drag above it to accelerate and below it to slow down. Click to add; double-click or right-click an interior point to remove it.";
    instructions.style.cssText = "color:#aaa;margin-bottom:10px;line-height:1.4";
    panel.appendChild(instructions);

    const status = document.createElement("div");
    status.style.cssText = "color:#9fc1ff;margin:0 0 10px 54px;font-variant-numeric:tabular-nums";
    panel.appendChild(status);

    const canvas = document.createElement("canvas");
    canvas.style.cssText = [
        "display:block",
        "width:100%",
        "height:min(50vw,430px)",
        "min-height:300px",
        "background:#151515",
        "border:1px solid #444",
        "border-radius:4px",
        "touch-action:none",
        "cursor:crosshair",
    ].join(";");
    panel.appendChild(canvas);

    const footer = document.createElement("div");
    footer.style.cssText = "display:flex;gap:8px;justify-content:flex-end;margin-top:12px";
    panel.appendChild(footer);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);

    const margins = { left: 65, right: 22, top: 22, bottom: 43 };
    let displayWidth = 1;
    let displayHeight = 1;

    function isSmooth() {
        const widget = node.widgets?.find((item) => item.name === "interpolation");
        return (widget?.value || "smooth") === "smooth";
    }

    function graphBounds() {
        return {
            left: margins.left,
            right: displayWidth - margins.right,
            top: margins.top,
            bottom: displayHeight - margins.bottom,
        };
    }

    function pointToPixel(point) {
        const bounds = graphBounds();
        return [
            bounds.left + point[0] * (bounds.right - bounds.left),
            bounds.bottom - speedToNormalized(point[1]) * (bounds.bottom - bounds.top),
        ];
    }

    function pixelToPoint(x, y) {
        const bounds = graphBounds();
        return [
            clamp((x - bounds.left) / (bounds.right - bounds.left), 0, 1),
            normalizedToSpeed((bounds.bottom - y) / (bounds.bottom - bounds.top)),
        ];
    }

    function eventPosition(event) {
        const rectangle = canvas.getBoundingClientRect();
        return [event.clientX - rectangle.left, event.clientY - rectangle.top];
    }

    function nearestPoint(x, y, radius = 13) {
        let bestIndex = -1;
        let bestDistance = radius * radius;
        points.forEach((point, index) => {
            const pixel = pointToPixel(point);
            const distance = (pixel[0] - x) ** 2 + (pixel[1] - y) ** 2;
            if (distance <= bestDistance) {
                bestDistance = distance;
                bestIndex = index;
            }
        });
        return bestIndex;
    }

    function draw() {
        const context = canvas.getContext("2d");
        context.clearRect(0, 0, displayWidth, displayHeight);
        const bounds = graphBounds();
        const speedLines = [0.25, 0.5, 1, 2, 4];

        context.lineWidth = 1;
        context.font = "12px sans-serif";
        speedLines.forEach((speed) => {
            const y = bounds.bottom - speedToNormalized(speed) * (bounds.bottom - bounds.top);
            context.strokeStyle = speed === 1 ? "#777" : "#303030";
            context.setLineDash(speed === 1 ? [6, 5] : []);
            context.beginPath();
            context.moveTo(bounds.left, y);
            context.lineTo(bounds.right, y);
            context.stroke();
            context.setLineDash([]);
            context.fillStyle = speed === 1 ? "#ccc" : "#777";
            context.textAlign = "right";
            context.fillText(`${speed}x`, bounds.left - 10, y + 4);
        });

        context.strokeStyle = "#303030";
        for (let index = 0; index <= 4; index += 1) {
            const x = bounds.left + index / 4 * (bounds.right - bounds.left);
            context.beginPath();
            context.moveTo(x, bounds.top);
            context.lineTo(x, bounds.bottom);
            context.stroke();
        }

        const smooth = isSmooth();
        context.strokeStyle = "#72a8ff";
        context.lineWidth = 3;
        context.beginPath();
        for (let step = 0; step <= 320; step += 1) {
            const x = step / 320;
            const pixel = pointToPixel([x, evaluateSpeed(points, x, smooth)]);
            if (step === 0) {
                context.moveTo(pixel[0], pixel[1]);
            } else {
                context.lineTo(pixel[0], pixel[1]);
            }
        }
        context.stroke();

        points.forEach((point, index) => {
            const pixel = pointToPixel(point);
            context.beginPath();
            context.arc(pixel[0], pixel[1], index === selectedIndex ? 7 : 6, 0, Math.PI * 2);
            context.fillStyle = index === selectedIndex ? "#fff" : "#72a8ff";
            context.fill();
            context.strokeStyle = "#111";
            context.lineWidth = 2;
            context.stroke();
        });

        context.fillStyle = "#aaa";
        context.font = "12px sans-serif";
        context.textAlign = "center";
        context.fillText("SOURCE PROGRESS", (bounds.left + bounds.right) / 2, displayHeight - 12);
        context.fillStyle = "#777";
        context.textAlign = "left";
        context.fillText("0%", bounds.left - 4, bounds.bottom + 16);
        context.textAlign = "right";
        context.fillText("100%", bounds.right + 4, bounds.bottom + 16);

        const ratio = durationRatio(points, smooth);
        const selected = selectedIndex >= 0 ? `  Selected: ${points[selectedIndex][1].toFixed(2)}x` : "";
        status.textContent = `Estimated duration: ${ratio.toFixed(3)}x source${selected}`;
    }

    function resize() {
        const rectangle = canvas.getBoundingClientRect();
        const ratio = window.devicePixelRatio || 1;
        displayWidth = rectangle.width;
        displayHeight = rectangle.height;
        canvas.width = Math.max(1, Math.round(displayWidth * ratio));
        canvas.height = Math.max(1, Math.round(displayHeight * ratio));
        canvas.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
        draw();
    }

    function removePoint(index) {
        if (index <= 0 || index >= points.length - 1) {
            return;
        }
        points.splice(index, 1);
        selectedIndex = -1;
        draw();
    }

    function updateDraggedPoint(index, point) {
        point[1] = clamp(point[1], MIN_SPEED, MAX_SPEED);
        if (index === 0) {
            point[0] = 0;
        } else if (index === points.length - 1) {
            point[0] = 1;
        } else {
            point[0] = clamp(
                point[0],
                points[index - 1][0] + EPSILON,
                points[index + 1][0] - EPSILON,
            );
        }
        points[index] = point;
    }

    canvas.addEventListener("pointerdown", (event) => {
        const position = eventPosition(event);
        const existing = nearestPoint(position[0], position[1]);
        if (existing >= 0) {
            selectedIndex = existing;
            draggingIndex = existing;
            canvas.setPointerCapture(event.pointerId);
            draw();
            return;
        }

        const point = pixelToPoint(position[0], position[1]);
        let insertion = 1;
        while (insertion < points.length && points[insertion][0] < point[0]) {
            insertion += 1;
        }
        if (insertion <= 0 || insertion >= points.length) {
            return;
        }
        point[0] = clamp(
            point[0],
            points[insertion - 1][0] + EPSILON,
            points[insertion][0] - EPSILON,
        );
        points.splice(insertion, 0, point);
        selectedIndex = insertion;
        draggingIndex = insertion;
        canvas.setPointerCapture(event.pointerId);
        draw();
    });

    canvas.addEventListener("pointermove", (event) => {
        if (draggingIndex < 0) {
            return;
        }
        const position = eventPosition(event);
        updateDraggedPoint(draggingIndex, pixelToPoint(position[0], position[1]));
        draw();
    });

    function endDrag(event) {
        if (draggingIndex >= 0 && canvas.hasPointerCapture(event.pointerId)) {
            canvas.releasePointerCapture(event.pointerId);
        }
        draggingIndex = -1;
    }
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("dblclick", (event) => {
        const position = eventPosition(event);
        removePoint(nearestPoint(position[0], position[1]));
    });
    canvas.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        const position = eventPosition(event);
        removePoint(nearestPoint(position[0], position[1]));
    });

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);

    function close() {
        resizeObserver.disconnect();
        window.removeEventListener("keydown", keyHandler);
        overlay.remove();
    }

    function keyHandler(event) {
        if (event.key === "Escape") {
            close();
        } else if ((event.key === "Delete" || event.key === "Backspace") && selectedIndex >= 0) {
            event.preventDefault();
            removePoint(selectedIndex);
        }
    }
    window.addEventListener("keydown", keyHandler);
    overlay.addEventListener("pointerdown", (event) => {
        if (event.target === overlay) {
            close();
        }
    });

    footer.appendChild(button("Reset 1x", () => {
        points = clonePoints(DEFAULT_POINTS);
        selectedIndex = -1;
        draw();
    }));
    footer.appendChild(button("Cancel", close));
    footer.appendChild(button("Apply", () => {
        setWidgetValue(pointWidget, serializePoints(points));
        setWidgetValue(presetWidget, "custom");
        node.setDirtyCanvas?.(true, true);
        node.graph?.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        close();
    }, true));

    requestAnimationFrame(resize);
}

app.registerExtension({
    name: "cadence.speedCurveEditor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "CadenceSpeedCurve") {
            return;
        }

        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function onNodeCreated() {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const pointWidget = this.widgets?.find((widget) => widget.name === "speed_points");
            const presetWidget = this.widgets?.find((widget) => widget.name === "preset");
            if (!pointWidget || !presetWidget) {
                return result;
            }

            pointWidget.hidden = true;
            pointWidget.computeSize = () => [0, -4];

            const originalPresetCallback = presetWidget.callback;
            presetWidget.callback = (value) => {
                if (value !== "custom" && SPEED_PRESETS[value]) {
                    pointWidget.value = serializePoints(presetPoints(value));
                    pointWidget.callback?.(pointWidget.value);
                }
                originalPresetCallback?.call(presetWidget, value);
                this.setDirtyCanvas?.(true, true);
            };

            if (!this.widgets?.some((widget) => widget.name === "Edit Speed Curve")) {
                this.addWidget(
                    "button",
                    "Edit Speed Curve",
                    null,
                    () => openSpeedEditor(this, pointWidget, presetWidget),
                );
            }
            this.setSize([
                Math.max(this.size?.[0] || 0, 300),
                this.computeSize()[1],
            ]);
            return result;
        };
    },
});
