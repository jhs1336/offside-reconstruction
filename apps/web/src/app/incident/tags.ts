/** The number and distance tags drawn into a saved picture, as they are on screen. */
import type { Paint } from '../people';

/** `x`, `y`: the middle of its bottom edge. `k`: its size (1: as on a normal screen). */
export function drawTag(ctx: CanvasRenderingContext2D, x: number, y: number, text: string, paint: Paint, k: number, ringed = false): void {
  ctx.save();
  ctx.font = `700 ${11 * k}px "Archivo Variable", system-ui, sans-serif`;
  const width = Math.max(18 * k, ctx.measureText(text).width + 9 * k);
  const height = 17 * k;
  ctx.beginPath();
  ctx.roundRect(x - width / 2, y - height, width, height, 4 * k);
  ctx.strokeStyle = ringed ? '#ffffff' : 'rgb(0 0 0 / 40%)';
  ctx.lineWidth = (ringed ? 3 : 2) * k;
  ctx.stroke();
  ctx.fillStyle = paint.fill;
  ctx.fill();
  ctx.fillStyle = paint.ink;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y - height / 2 + 0.5 * k);
  ctx.restore();
}
