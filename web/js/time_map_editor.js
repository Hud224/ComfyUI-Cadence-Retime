import { app } from "../../../scripts/app.js";

const DEFAULT_POINTS = [[0, 0], [1, 1]];
const EPSILON = 0.001;

function clamp(value, minimum, maximum) {
    return Math.min(Math.max(value, minimum), maximum);
}

function clonePoints(points) {
    return points.map((point) => [point[0], point[1]]);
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
        points[0] = [0, 0];
        points[points.length - 1] = [1, 1];
        for (let index = 1; index < points.length - 1; index += 1) {
            points[index][0] = clamp(
                points[index][0],
                points[index - 1][0] + EPSILON,
                points[index + 1][0] - EPSILON,
            );
            points[index][1] = clamp(
                points[index][1],
                points[index - 1][1],
                points[index + 1][1],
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

function monotoneTangents(points) {
    const widths = [];
    const slopes = [];
    for (let index = 0; index < points.length - 1; index += 1) {
        const width = points[index + 1][0] - points[index][0];
        widths.push(width);
        slopes.push((points[index + 1][1] - points[index][1]) / width);
    }

    const tangents = new Array(points.length).fill(0);
    tangents[0] = slopes[0];
    tangents[tangents.length - 1] = slopes[slopes.length - 1];
    for (let index = 1; index < points.length - 1; index += 1) {
        tangents[index] = slopes[index - 1] === 0 || slopes[index] === 0
            ? 0
            : (slopes[index - 1] + slopes[index]) * 0.5;
    }

    for (let index = 0; index < slopes.length; index += 1) {
        const slope = slopes[index];
        if (slope === 0) {
            tangents[index] = 0;
            tangents[index + 1] = 0;
            continue;
        }
        const leftRatio = tangents[index] / slope;
        const rightRatio = tangents[index + 1] / slope;
        const magnitude = leftRatio * leftRatio + rightRatio * rightRatio;
        if (magnitude > 9) {
            const scale = 3 / Math.sqrt(magnitude);
            tangents[index] = scale * leftRatio * slope;
            tangents[index + 1] = scale * rightRatio * slope;
        }
    }
    return tangents;
}

function evaluateCurve(points, x, smooth) {
    const tangents = smooth ? monotoneTangents(points) : null;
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
            return clamp(value, left[1], right[1]);
        }
    }
    return points[points.length - 1][1];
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

function openCurveEditor(node, pointWidget) {
    let points = parsePoints(pointWidget.value);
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
        "width:min(820px,calc(100vw - 32px))",
        "background:#1d1d1d",
        "border:1px solid #555",
        "border-radius:7px",
        "box-shadow:0 16px 48px rgba(0,0,0,.5)",
        "padding:16px",
        "color:#ddd",
        "font:13px sans-serif",
    ].join(";");

    const heading = document.createElement("div");
    heading.textContent = "Source-Time Curve";
    heading.style.cssText = "font-size:16px;font-weight:600;margin-bottom:4px";
    panel.appendChild(heading);

    const instructions = document.createElement("div");
    instructions.textContent = "Output time runs left to right. Source time runs bottom to top. Click to add, drag to shape, and double-click or right-click to remove an interior point.";
    instructions.style.cssText = "color:#aaa;margin-bottom:12px;line-height:1.4";
    panel.appendChild(instructions);

    const canvas = document.createElement("canvas");
    canvas.style.cssText = [
        "display:block",
        "width:100%",
        "height:min(52vw,430px)",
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

    const margins = { left: 54, right: 22, top: 22, bottom: 43 };
    let displayWidth = 1;
    let displayHeight = 1;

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
            bounds.bottom - point[1] * (bounds.bottom - bounds.top),
        ];
    }

    function pixelToPoint(x, y) {
        const bounds = graphBounds();
        return [
            clamp((x - bounds.left) / (bounds.right - bounds.left), 0, 1),
            clamp((bounds.bottom - y) / (bounds.bottom - bounds.top), 0, 1),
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

        context.strokeStyle = "#303030";
        context.lineWidth = 1;
        for (let index = 0; index <= 4; index += 1) {
            const amount = index / 4;
            const x = bounds.left + amount * (bounds.right - bounds.left);
            const y = bounds.bottom - amount * (bounds.bottom - bounds.top);
            context.beginPath();
            context.moveTo(x, bounds.top);
            context.lineTo(x, bounds.bottom);
            context.stroke();
            context.beginPath();
            context.moveTo(bounds.left, y);
            context.lineTo(bounds.right, y);
            context.stroke();
        }

        context.strokeStyle = "#666";
        context.setLineDash([5, 5]);
        context.beginPath();
        context.moveTo(bounds.left, bounds.bottom);
        context.lineTo(bounds.right, bounds.top);
        context.stroke();
        context.setLineDash([]);

        const interpolationWidget = node.widgets?.find(
            (widget) => widget.name === "interpolation",
        );
        const smooth = (interpolationWidget?.value || "smooth") === "smooth";
        context.strokeStyle = "#72a8ff";
        context.lineWidth = 3;
        context.beginPath();
        for (let step = 0; step <= 256; step += 1) {
            const x = step / 256;
            const pixel = pointToPixel([x, evaluateCurve(points, x, smooth)]);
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
        context.fillText("OUTPUT TIME", (bounds.left + bounds.right) / 2, displayHeight - 12);
        context.save();
        context.translate(15, (bounds.top + bounds.bottom) / 2);
        context.rotate(-Math.PI / 2);
        context.fillText("SOURCE TIME", 0, 0);
        context.restore();
        context.fillStyle = "#777";
        context.textAlign = "left";
        context.fillText("0", bounds.left - 4, bounds.bottom + 16);
        context.textAlign = "right";
        context.fillText("1", bounds.right + 4, bounds.bottom + 16);
        context.fillText("1", bounds.left - 10, bounds.top + 4);
    }

    function resize() {
        const rectangle = canvas.getBoundingClientRect();
        const ratio = window.devicePixelRatio || 1;
        displayWidth = rectangle.width;
        displayHeight = rectangle.height;
        canvas.width = Math.max(1, Math.round(displayWidth * ratio));
        canvas.height = Math.max(1, Math.round(displayHeight * ratio));
        const context = canvas.getContext("2d");
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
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

    canvas.addEventListener("pointerdown", (event) => {
        const position = eventPosition(event);
        const existing = nearestPoint(position[0], position[1]);
        if (existing >= 0) {
            selectedIndex = existing;
            if (existing > 0 && existing < points.length - 1) {
                draggingIndex = existing;
                canvas.setPointerCapture(event.pointerId);
            }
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
        point[1] = clamp(
            point[1],
            points[insertion - 1][1],
            points[insertion][1],
        );
        points.splice(insertion, 0, point);
        selectedIndex = insertion;
        draggingIndex = insertion;
        canvas.setPointerCapture(event.pointerId);
        draw();
    });

    canvas.addEventListener("pointermove", (event) => {
        if (draggingIndex < 1 || draggingIndex >= points.length - 1) {
            return;
        }
        const position = eventPosition(event);
        const point = pixelToPoint(position[0], position[1]);
        point[0] = clamp(
            point[0],
            points[draggingIndex - 1][0] + EPSILON,
            points[draggingIndex + 1][0] - EPSILON,
        );
        point[1] = clamp(
            point[1],
            points[draggingIndex - 1][1],
            points[draggingIndex + 1][1],
        );
        points[draggingIndex] = point;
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

    footer.appendChild(button("Reset Linear", () => {
        points = clonePoints(DEFAULT_POINTS);
        selectedIndex = -1;
        draw();
    }));
    footer.appendChild(button("Cancel", close));
    footer.appendChild(button("Apply", () => {
        pointWidget.value = serializePoints(points);
        if (typeof pointWidget.callback === "function") {
            pointWidget.callback(pointWidget.value);
        }
        node.setDirtyCanvas?.(true, true);
        node.graph?.setDirtyCanvas?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        close();
    }, true));

    requestAnimationFrame(resize);
}

app.registerExtension({
    name: "cadence.timeMapEditor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "CadenceTimeMapGraph") {
            return;
        }

        const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function onNodeCreated() {
            const result = originalOnNodeCreated?.apply(this, arguments);
            const pointWidget = this.widgets?.find(
                (widget) => widget.name === "control_points",
            );
            if (!pointWidget) {
                return result;
            }

            pointWidget.hidden = true;
            pointWidget.computeSize = () => [0, -4];
            if (!this.widgets?.some((widget) => widget.name === "Open Curve Editor")) {
                this.addWidget(
                    "button",
                    "Open Curve Editor",
                    null,
                    () => openCurveEditor(this, pointWidget),
                );
            }
            this.setSize([
                Math.max(this.size?.[0] || 0, 280),
                this.computeSize()[1],
            ]);
            return result;
        };
    },
});
