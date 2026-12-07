import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";

if (!globalThis.WebSocket) {
  console.log("SKIP: tarayıcı testi için Node 22+ gerekli");
  process.exit(0);
}

const [browser, url, pdfDir, profile] = process.argv.slice(2);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const child = spawn(browser, ["--headless=new", "--remote-debugging-port=0", "--no-first-run",
  `--user-data-dir=${profile}`, "about:blank"]);
setTimeout(() => {
  child.kill();
  console.log("failed: browser test took too long");
  process.exit(1);
}, 150000).unref();

async function debugPort() {
  for (let i = 0; i < 100; i++) {
    await sleep(200);
    try {
      const port = readFileSync(`${profile}/DevToolsActivePort`, "utf8").split("\n")[0];
      if (port) return port;
    } catch {}
  }
  throw new Error("browser did not start");
}

async function openTab(port) {
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve) => (socket.onopen = resolve));
  const pending = new Map();
  const tab = { errors: [], events: 0, socket };
  let id = 0;
  socket.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.method === "Runtime.exceptionThrown") tab.errors.push(message.params.exceptionDetails.text);
    if (message.method === "Network.requestWillBeSent" && message.params.request.url.includes("/queue/join")) tab.events++;
    pending.get(message.id)?.(message);
  };
  tab.send = (method, params = {}) => new Promise((resolve, reject) => {
    pending.set(++id, (message) => (message.error ? reject(new Error(message.error.message)) : resolve(message.result)));
    socket.send(JSON.stringify({ id, method, params }));
  });
  tab.run = async (expression) =>
    (await tab.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true })).result.value;
  tab.until = async (label, expression) => {
    for (let i = 0; i < 100; i++) {
      if (await tab.run(expression)) return;
      await sleep(200);
    }
    throw new Error(`timeout: ${label}`);
  };
  await tab.send("Runtime.enable");
  await tab.send("Network.enable");
  await tab.send("Page.navigate", { url });
  await tab.until("page loaded", `!!document.querySelector("#library-button")`);
  await sleep(1500);
  return tab;
}

const text = (value) => `document.body.innerText.includes(${JSON.stringify(value)})`;
const shown = (selector) => `!!document.querySelector(${JSON.stringify(selector)})?.getClientRects().length`;
const removeButton = (name) => `[...document.querySelectorAll("#library-dialog button.remove-pdf")]
  .find((button) => button.closest(".row").querySelector(".pdf-name").textContent.trim() === ${JSON.stringify(name)})`;
const escape = `document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))`;

const askAndConfirmAtOnce = (name) => `new Promise((resolve) => {
  let tries = 0;
  const timer = setInterval(() => {
    const button = ${removeButton(name)};
    if (!button?.dataset.shown && ++tries < 500) return;
    clearInterval(timer);
    button?.click();
    resolve(!!button?.dataset.shown);
  }, 10);
  ${removeButton(name)}.click();
})`;

function check(condition, label) {
  if (!condition) throw new Error(`failed: ${label}`);
  console.log("ok", label);
}

async function openLibrary(tab) {
  await tab.send("Page.bringToFront");
  await tab.run(`document.querySelector("#library-button").click()`);
  await tab.until("dialog open", `${shown("#library-dialog")} && !!document.querySelector("button.remove-pdf")`);
}

async function ask(tab, name) {
  await tab.send("Page.bringToFront");
  await tab.run(`${removeButton(name)}.click()`);
  await tab.until(`confirm for ${name}`, `${removeButton(name)}?.classList.contains("confirm-remove")`);
}

async function confirm(tab, name) {
  await tab.send("Page.bringToFront");
  await tab.run(`${removeButton(name)}.click()`);
}

try {
  const port = await debugPort();
  const first = await openTab(port);

  const before = first.events;
  await first.run(escape);
  await sleep(1000);
  check(first.events === before, "Esc with closed dialog sends nothing");

  await openLibrary(first);
  await ask(first, "a.pdf");
  await first.run(`document.querySelector("#library-close").click()`);
  await first.until("dialog closed", `!${shown("#library-dialog")}`);
  check(existsSync(`${pdfDir}/a.pdf`), "closing the dialog cancels removal");

  await openLibrary(first);
  await sleep(500);
  await first.send("Page.bringToFront");
  check(await first.run(askAndConfirmAtOnce("a.pdf")), "confirm button appears");
  await sleep(1200);
  check(existsSync(`${pdfDir}/a.pdf`), "instant confirm click is ignored");
  await confirm(first, "a.pdf");
  await first.until("a removed", text("a.pdf kaldırıldı"));
  check(existsSync(`${pdfDir}/removed/a.pdf`), "confirmed removal moves the file");

  await first.run(escape);
  await first.until("dialog closed by Esc", `!${shown("#library-dialog")}`);
  check(true, "Esc closes the open dialog");

  const second = await openTab(port);
  await openLibrary(second);
  await ask(second, "b.pdf");

  await openLibrary(first);
  await ask(first, "b.pdf");
  await sleep(900);
  await confirm(first, "b.pdf");
  await first.until("b removed", text("b.pdf kaldırıldı"));

  await sleep(900);
  await confirm(second, "b.pdf");
  await second.until("stale confirm", text("b.pdf zaten kaldırılmış"));
  check(true, "stale confirm reports already removed");

  await ask(first, "c.pdf");
  await sleep(900);
  await confirm(first, "c.pdf");
  await first.until("c removed", text("c.pdf kaldırıldı"));

  await second.send("Page.bringToFront");
  await second.run(`${removeButton("c.pdf")}?.click()`);
  await second.until("stale ask", text("c.pdf zaten kaldırılmış"));
  check(true, "stale ask reports already removed");

  check(first.errors.length + second.errors.length === 0, "no page errors");
  first.socket.close();
  second.socket.close();
} finally {
  child.kill();
}
