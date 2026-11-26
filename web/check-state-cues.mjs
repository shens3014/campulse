import assert from "node:assert/strict";
import { StateCues } from "./src/state-cues.js";
import { compareScale } from "./src/range.js";
import { loadAwakeRest, saveAwakeRest, loadHistory, saveHistory } from "./src/baseline.js";

const names = ["mouthSmile","mouthFrown","browDown","mouthPress","cheekSquint"];
function face(actions) {
  const scores = { jawOpen: 0, browInnerUp: 0, ...actions };
  for (const key of names) for (const side of ["Left", "Right"]) scores[key+side] = actions[key+side] ?? actions[key] ?? 0;
  return Object.entries(scores).map(([categoryName, score]) => ({categoryName, score}));
}
function gaze(x) {
  const p = [];
  for (const [iris,left,right] of [[468,33,133],[473,362,263]]) {
    p[left] = {x:0.3}; p[right] = {x:0.4}; p[iris] = {x:0.3+x*0.1};
  }
  return p;
}
const eye = { ear: 0.3, closed: false, perclos: 0.02, rate: 16 };
const awake = { perclos: 0.02 };
function observe(actions, {moving=false, eyes=eye, baseline=awake, count=110} = {}) {
  const tracker = new StateCues();
  let state;
  for (let i=0; i<count; i++) {
    const x = moving ? 0.5+0.18*Math.sin(i/8) : 0.5;
    state = tracker.update(i/20, face(actions), gaze(x), eyes, baseline, true);
  }
  return state;
}
for (const [actions,label] of [
  [{mouthSmile:0.7,cheekSquint:0.4}, "开心样"],
  [{mouthFrown:0.5,browInnerUp:0.4}, "难过样"],
  [{browDown:0.6,mouthPress:0.4}, "愤怒样"],
]) assert.equal(observe(actions).expression,label);
assert.equal(observe({mouthSmile:0.7,cheekSquint:0.4}, {eyes:{...eye,perclos:0.2}}).activity, "疲惫样");
assert.equal(observe({}).activity, "呆滞样");
assert.equal(observe({}, {moving:true}).activity, "精神样");
assert.equal(observe({}, {moving:true,baseline:null}).activity, "观察中");
assert.equal(observe({mouthSmile:0.6,cheekSquint:0.6,browDown:0.6,mouthPress:0.6}).expression, "观察中");
assert.equal(observe({mouthSmileLeft:0.8,cheekSquint:0.6}).expression, "观察中");
assert.equal(observe({mouthSmile:0.7,cheekSquint:0.4}, {count:4}).expression, "观察中");
const cues = new StateCues(), happy = face({mouthSmile:0.8,cheekSquint:0.5});
for (let i=0;i<=20;i++) cues.update(i/20,happy,gaze(0.5),eye,awake,true);
assert.equal(cues.update(1.1,happy,gaze(0.5),eye,awake,false).expression,"观察中");
assert.equal(cues.update(1.2,happy,gaze(0.5),eye,awake,true).expression,"观察中");
assert.equal(cues.update(2,happy,gaze(0.5),eye,awake,true).expression,"观察中");
assert.equal(cues.update(2.1,[],gaze(0.5),eye,awake,true).activity,"观察中");

const base = {head:0.2, shoulder:0.4};
const actions = [{head:1.14,body:1.12},{head:1.09,body:1.01}];
assert.equal(compareScale(base,{head:0.2*1.14,shoulder:0.4*1.12}, actions).label,"整体靠近");
assert.equal(compareScale(base,{head:0.2*1.09,shoulder:0.4*1.01}, actions).label,"头部相对靠近（疑似）");

const data = new Map();
const store = { getItem:key=>data.get(key), setItem:(key,v)=>data.set(key,v) };
store.setItem("campulse.awakeRest.v1", JSON.stringify({hr:72, blinkRate:12}));
assert.equal(loadAwakeRest(store).hrCount,1);
assert.equal(saveAwakeRest({hr:70},store).hr,71);
assert.equal(saveAwakeRest({blinkRate:18},store).eyeCount,2);
for(let i=0;i<32;i++) saveHistory({hr:65+i,seconds:30,usable:20},store);
assert.equal(loadHistory(store).length,30);
assert.equal(loadHistory(store)[0].hr,67);
assert.equal(loadAwakeRest(store).hrCount,2);
console.log("Six cues, uncertain observations, action references, migration and history passed");
