// Scenario selector: swaps the segment video, its poster and its caption.
document.querySelectorAll('.clip-viewer').forEach((viewer) => {
  const video = viewer.querySelector('video');
  const caption = viewer.querySelector('.video-caption');
  const buttons = viewer.querySelectorAll('button[data-clip]');
  buttons.forEach((button) => {
    button.addEventListener('click', () => {
      buttons.forEach((b) => {
        b.classList.toggle('is-dark', b === button);
        b.setAttribute('aria-pressed', b === button ? 'true' : 'false');
      });
      const clip = button.dataset.clip;
      video.poster = `static/images/poster_${clip}.jpg`;
      video.src = `static/videos/${clip}.mp4`;
      video.load();
      if (caption) caption.innerHTML = button.dataset.caption;
    });
  });
});
