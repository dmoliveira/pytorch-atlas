// The seven films share four six-second scenes with their WebVTT tracks.
// Speech and video run on different clocks. Never advance on just one of them.
const span = 6;
let active;

export function stopSpeech() {
  if (!active) return;
  const session = active;
  active = undefined;
  session.dispose();
  window.speechSynthesis.cancel();
}

function playScene(video, index, still, finished) {
  const from = span * index;
  const end = from + span;
  let frame,
    deadline,
    stopped = false;
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const cleanup = () => {
    stopped = true;
    controller.abort();
    clearTimeout(deadline);
    cancelAnimationFrame(frame);
    video.pause();
  };
  const finish = (freeze = false) => {
    if (stopped) return;
    cleanup();
    // Keep the final frame in this cue while the slower clock catches up.
    video.currentTime = freeze ? from + span / 2 : end - 1 / 15;
    finished();
  };
  const observe = () => {
    if (stopped) return;
    if (video.currentTime >= end - 1 / 30) finish();
    else frame = requestAnimationFrame(observe);
  };
  if (still || video.error) {
    finish(true);
    return cleanup;
  }
  // A stalled download should fall back to a spoken slide instead of hanging.
  deadline = setTimeout(
    () => finish(true),
    (12 + span / Math.max(0.25, video.playbackRate)) * 1000,
  );
  video.currentTime = from;
  // RAF may be suspended on a background tab. The media events remain useful.
  video.addEventListener(
    "timeupdate",
    () => {
      if (video.currentTime >= end - 1 / 30) finish();
    },
    options,
  );
  video.addEventListener("ended", () => finish(), options);
  video.addEventListener("error", () => finish(true), options);
  video
    .play()
    .then(() => {
      if (!stopped) observe();
    })
    .catch(() => finish(true));
  return cleanup;
}

export function speak(button, lines, notify, video) {
  const toggled = active?.button === button;
  stopSpeech();
  if (toggled) return;
  if (!window.speechSynthesis || !window.SpeechSynthesisUtterance)
    return notify("Speech is unavailable here. Use the written text.");
  const film = video?.closest(".film");
  const current = film?.querySelector(".nowReading");
  const rate = film?.querySelector(".voiceSpeed");
  const previousControls = video?.controls;
  const captions = video?.textTracks[0];
  const previousMode = captions?.mode;
  const label = button.innerHTML;
  let disposeScene,
    timer,
    lineIndex = -1;
  const session = {
    button,
    video,
    dispose() {
      clearTimeout(timer);
      disposeScene?.();
      if (video) {
        video.pause();
        video.controls = previousControls;
        if (captions) captions.mode = previousMode;
        current.hidden = true;
        current.textContent = "";
        rate.disabled = false;
      }
      button.innerHTML = label;
      button.setAttribute("aria-pressed", "false");
    },
  };
  active = session;
  if (video) {
    video.pause();
    video.controls = false;
    // The separate live caption stays readable when the picture has paused.
    if (captions) captions.mode = "hidden";
    rate.disabled = true;
  }
  button.textContent = "Stop narration";
  button.setAttribute("aria-pressed", "true");
  const read = (index) => {
    if (active !== session) return;
    if (index >= lines.length) return stopSpeech();
    lineIndex = index;
    const valid = () => active === session && lineIndex === index;
    const line = new SpeechSynthesisUtterance(lines[index]);
    line.lang = "en-US";
    if (rate) line.rate = Number(rate.value);
    let spoken = false,
      shown = !video,
      started = false;
    const advance = () => {
      if (valid() && spoken && shown) read(index + 1);
    };
    const fail = () => {
      if (!valid()) return;
      stopSpeech();
      notify("No voice available. Use the written text.");
    };
    const begin = () => {
      if (!valid() || started) return;
      started = true;
      clearTimeout(timer);
      if (video) {
        current.hidden = false;
        current.textContent = lines[index];
        disposeScene = playScene(
          video,
          index,
          matchMedia("(prefers-reduced-motion: reduce)").matches,
          () => {
            shown = true;
            advance();
          },
        );
      }
    };
    line.onstart = begin;
    line.onend = () => {
      if (!valid()) return;
      // Some speech engines omit the start event.
      begin();
      spoken = true;
      advance();
    };
    line.onerror = fail;
    timer = setTimeout(fail, 15000);
    try {
      window.speechSynthesis.speak(line);
    } catch {
      fail();
    }
  };
  read(0);
}

export function wireNarration(film, lines, notify) {
  const video = film.querySelector("video");
  const button = film.querySelector(".listen");
  video.onplay = () => {
    if (active && active.video !== video) stopSpeech();
  };
  button.onclick = () => speak(button, lines, notify, video);
  for (const button of film.querySelectorAll("[data-cue]")) {
    button.onclick = () => {
      stopSpeech();
      video.pause();
      video.currentTime = Number(button.dataset.cue) * span + 0.1;
      video.focus({ preventScroll: true });
      video.scrollIntoView({ block: "nearest" });
    };
  }
}
