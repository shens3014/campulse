import assert from "node:assert/strict";
import { GazeTracker } from "./src/gaze.js";

const WIDTH = 1280;
const HEIGHT = 720;

function frame({ x = 0, y = 0, yaw = 0, pitch = 0, roll = 0, open = 0.26, secondX = x } = {}) {
  const landmarks = [];
  for (const [i, [left, right, upper, lower, iris]] of [[33, 133, 159, 145, 468], [362, 263, 386, 374, 473]].entries()) {
    const cx = 590 + i * 100;
    const cy = 310;
    const eyeWidth = 48;
    const point = (u, v) => ({
      x: (cx + eyeWidth * (u * Math.cos(roll) - v * Math.sin(roll))) / WIDTH,
      y: (cy + eyeWidth * (u * Math.sin(roll) + v * Math.cos(roll))) / HEIGHT,
    });
    landmarks[left] = point(-0.5, 0);
    landmarks[right] = point(0.5, 0);
    landmarks[upper] = point(0, -open / 2);
    landmarks[lower] = point(0, open / 2);
    landmarks[iris] = point(i === 0 ? x : secondX, y);
  }
  const data = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    Math.sin(yaw) * Math.cos(pitch), -Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch), 0,
    0, 0, -30, 1,
  ];
  return [landmarks, { rows: 4, columns: 4, data }, WIDTH, HEIGHT];
}

function feed(tracker, start, duration, input = frame()) {
  let result;
  for (let i = 0; i <= Math.round(duration * 20); i++) {
    result = tracker.update(start + i / 20, ...input);
  }
  return result;
}

const tracker = new GazeTracker();
const front = frame({ x: 0.04, y: -0.02, yaw: 0.1 });
assert.equal(feed(tracker, 0, 1.5, front).status, "calibrating");
assert.equal(feed(tracker, 1.55, 0.6, front).status, "forward");

const left = frame({ x: 0.24, y: -0.02, yaw: 0.1 });
assert.equal(feed(tracker, 2.2, 0.3, left).status, "forward");
assert.equal(feed(tracker, 2.55, 0.4, front).status, "forward");
assert.deepEqual(feed(tracker, 3, 0.9, left), { status: "away", direction: "左" });
assert.deepEqual(feed(tracker, 3.95, 0.4, front), { status: "forward", direction: null });

const down = frame({ x: 0.04, y: 0.12, yaw: 0.1, roll: 0.2 });
assert.deepEqual(feed(tracker, 4.4, 0.9, down), { status: "away", direction: "下" });
assert.equal(feed(tracker, 5.35, 0.2, frame({ open: 0.04 })).status, "unavailable");
assert.equal(tracker.update(5.6, null).status, "unavailable");
assert.equal(feed(tracker, 5.65, 0.3, left).status, "checking");
assert.equal(feed(tracker, 6.5, 0.4, left).status, "checking");
assert.equal(feed(tracker, 6.95, 0.5, left).status, "away");

const disagree = frame({ x: 0.24, secondX: -0.12 });
assert.equal(feed(tracker, 7.5, 0, disagree).status, "unavailable");
const headOnly = frame({ x: 0.04, y: -0.02, yaw: -0.3 });
assert.deepEqual(feed(tracker, 7.55, 0.9, headOnly), { status: "away", direction: "右" });
const counterRotation = frame({ x: 0.21, y: -0.02, yaw: -0.3 });
assert.equal(feed(tracker, 8.5, 0.4, counterRotation).status, "forward");

tracker.reset();
assert.equal(feed(tracker, 10, 1.1, front).status, "calibrating");
assert.equal(feed(tracker, 11.15, 1.2, left).status, "calibrating");
assert.equal(feed(tracker, 12.4, 1, left).status, "forward");
assert.equal(tracker.update(13.45, frame()[0], null, WIDTH, HEIGHT).status, "unavailable");
const up = frame({ x: 0.24, y: -0.16, yaw: 0.1 });
assert.deepEqual(feed(tracker, 13.5, 0.9, up), { status: "away", direction: "上" });

console.log("gaze calibration, brief glances, sustained directions, compensation and invalid frames passed");
