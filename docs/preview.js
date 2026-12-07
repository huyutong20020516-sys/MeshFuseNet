const viewControl = document.querySelector('.view-control');
const views = document.querySelectorAll('[data-view]');

viewControl.hidden = false;
viewControl.addEventListener('change', (event) => {
  const selected = event.target.value;
  for (const view of views) {
    view.hidden = view.dataset.view !== selected;
  }
});
