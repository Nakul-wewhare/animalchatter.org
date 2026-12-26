(() => {
  const video = document.getElementById("hero-acoustic-video");
  if (!video) return;

  // Let visitors compare the recordings without overlapping the two audio tracks.
  const examples = document.querySelectorAll(".behaviour-pair video");
  for (const clip of examples) {
    clip.addEventListener("play", () => {
      for (const other of examples) {
        if (other !== clip) other.pause();
      }
    });
  }

  // Keep native controls available even when autoplay is blocked.
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  if (!motion.matches) video.play().catch(() => {});
  motion.addEventListener("change", () => {
    if (motion.matches) video.pause();
  });
})();
