"use client";

import { useEffect, useRef } from "react";

import { cn } from "@/lib/cn";

const PARTICLE_COLORS = ["#8052ff", "#ffb829", "#15846e", "#c084fc", "#2dd4bf"] as const;
const PARTICLE_COUNT = 28;

type Particle = {
  x: number;
  y: number;
  size: number;
  rotation: number;
  spin: number;
  vx: number;
  vy: number;
  color: string;
};

function makeParticles(width: number, height: number): Particle[] {
  return Array.from({ length: PARTICLE_COUNT }, (_, index) => {
    const seed = index + 1;
    return {
      x: ((seed * 97) % 1000) / 1000 * width,
      y: ((seed * 53) % 1000) / 1000 * height,
      size: 10 + (seed % 7) * 3,
      rotation: (seed * 0.7) % (Math.PI * 2),
      spin: ((seed % 5) - 2) * 0.004,
      vx: ((seed % 3) - 1) * 0.18,
      vy: (((seed * 3) % 3) - 1) * 0.14,
      color: PARTICLE_COLORS[index % PARTICLE_COLORS.length],
    };
  });
}

function drawTriangle(
  ctx: CanvasRenderingContext2D,
  particle: Particle,
): void {
  const { x, y, size, rotation, color } = particle;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rotation);
  ctx.beginPath();
  ctx.moveTo(0, -size);
  ctx.lineTo(size * 0.9, size * 0.7);
  ctx.lineTo(-size * 0.9, size * 0.7);
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.25;
  ctx.stroke();
  ctx.restore();
}

/** Decorative outlined-triangle field for empty Creator and Library states. */
export function ParticleField({ className }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let particles: Particle[] = [];
    let frameId = 0;
    let width = 0;
    let height = 0;

    const resize = () => {
      const parent = canvas.parentElement;
      width = parent?.clientWidth ?? canvas.clientWidth;
      height = parent?.clientHeight ?? canvas.clientHeight;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.floor(width * ratio));
      canvas.height = Math.max(1, Math.floor(height * ratio));
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      particles = makeParticles(width, height);
    };

    const paint = () => {
      context.clearRect(0, 0, width, height);
      for (const particle of particles) {
        drawTriangle(context, particle);
      }
    };

    const tick = () => {
      for (const particle of particles) {
        particle.x += particle.vx;
        particle.y += particle.vy;
        particle.rotation += particle.spin;
        if (particle.x < -20) {
          particle.x = width + 20;
        } else if (particle.x > width + 20) {
          particle.x = -20;
        }
        if (particle.y < -20) {
          particle.y = height + 20;
        } else if (particle.y > height + 20) {
          particle.y = -20;
        }
      }
      paint();
      frameId = window.requestAnimationFrame(tick);
    };

    const start = () => {
      window.cancelAnimationFrame(frameId);
      resize();
      paint();
      if (!motionQuery.matches) {
        frameId = window.requestAnimationFrame(tick);
      }
    };

    start();
    const observer = new ResizeObserver(() => {
      start();
    });
    if (canvas.parentElement) {
      observer.observe(canvas.parentElement);
    }
    motionQuery.addEventListener("change", start);

    return () => {
      window.cancelAnimationFrame(frameId);
      observer.disconnect();
      motionQuery.removeEventListener("change", start);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden
      className={cn("pointer-events-none absolute inset-0 h-full w-full", className)}
    />
  );
}
