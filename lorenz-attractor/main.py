"""Orchestrator: Taichi + Pygame init, startup integration, main loop, controls.

Wires simulation -> camera -> render -> draw each frame. Minimal controls:
ESC / window close quits, SPACE pauses camera rotation, R toggles reduced motion.
A frame whose inputs did not change (paused or frozen camera, no new points) is
re-presented from a cached composite instead of being re-drawn.
"""

import gc

import taichi as ti
import pygame

import simulation
import render as render_mod
from camera import Camera
from axis import Axis
import draw as draw_mod

WIDTH, HEIGHT = 1280, 800
FPS = 60
MAX_DT = 1.0 / 30.0
REVEAL_DURATION_SEC = 108.0


def main():
    ti.init(arch=ti.cpu)
    pygame.init()
    try:
        surface = pygame.display.set_mode(
            (WIDTH, HEIGHT), flags=pygame.DOUBLEBUF, vsync=1)
    except pygame.error:
        surface = pygame.display.set_mode(
            (WIDTH, HEIGHT), flags=pygame.DOUBLEBUF)
    pygame.display.set_caption("Lorenz Attractor")
    clock = pygame.time.Clock()
    # Offscreen frame we composite into, so an unchanged frame can be presented
    # again without re-projecting and re-drawing every segment.
    canvas = pygame.Surface((WIDTH, HEIGHT)).convert()

    trails = simulation.compute_trails()
    renderer = render_mod.Renderer(trails, WIDTH, HEIGHT)
    color_lists = renderer.color_lists
    camera = Camera()
    axis = Axis(trails.reshape(-1, 3))

    point_cap = simulation.POINT_CAP
    base_rate = point_cap / REVEAL_DURATION_SEC
    revealed = 1.0
    speed = 1.0

    # The draw pass allocates ~30k throwaway Python objects per frame. Left on,
    # the generational collector periodically fires mid-frame and stutters it.
    # Nothing here builds reference cycles, so refcounting frees all of it.
    gc.disable()

    frame = 0
    running = True
    last_scene = None
    while running:
        # Clamp: one slow frame must not teleport the camera, which reads as
        # judder even when the average framerate is fine.
        dt = min(clock.tick(FPS) / 1000.0, MAX_DT)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    camera.paused = not camera.paused
                elif event.key == pygame.K_r:
                    camera.reduced_motion = not camera.reduced_motion
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    camera.dragging = True
                    pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND)
                    pygame.mouse.get_rel()
                elif event.button == 3:
                    camera.frozen = not camera.frozen
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    camera.dragging = False
                    pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)
            elif event.type == pygame.MOUSEMOTION:
                if camera.dragging:
                    camera.handle_mouse_drag(event.rel[0])
            elif event.type == pygame.MOUSEWHEEL:
                speed = max(0.1, min(5.0, speed + event.y * 0.1))

        camera.update(dt)
        if not camera.paused:
            revealed = revealed + base_rate * speed * dt
        trail_drawn = min(int(revealed), point_cap)
        particle_idx = int(revealed) % point_cap

        # These two ints, plus the yaw, are everything the image depends on: the
        # composite is exact whenever all three are unchanged. (Keying on
        # `revealed` instead would redraw on sub-point growth that `int()`
        # discards anyway, which matters at low scroll speeds.)
        scene = (camera.yaw, trail_drawn, particle_idx)
        if scene != last_scene:
            last_scene = scene
            screen_pts = renderer.project(camera.yaw, camera.pitch)
            axis_pts = renderer.project_points(axis.points, camera.yaw, camera.pitch)

            canvas.fill((0, 0, 0))
            draw_mod.draw_axis(canvas, axis_pts, axis)
            for p in range(renderer.m):
                draw_mod.draw_segments(canvas, screen_pts[p], color_lists[p], trail_drawn)
                draw_mod.draw_particle(canvas, screen_pts[p], color_lists[p], particle_idx)
            draw_mod.draw_ui(canvas)

        surface.blit(canvas, (0, 0))
        pygame.display.flip()

        frame += 1
        if frame % 15 == 0:
            if trail_drawn < point_cap:
                pct = trail_drawn * 100 // point_cap
                pygame.display.set_caption(
                    f"Lorenz Attractor - drawing {pct}% - {speed:.1f}x - {int(clock.get_fps())} fps")
            else:
                pygame.display.set_caption(
                    f"Lorenz Attractor - {speed:.1f}x - {int(clock.get_fps())} fps")

    pygame.quit()


if __name__ == "__main__":
    main()
