"""Pygame visualization of road boundaries, sensor rays, and vehicle state."""
import numpy as np
import pygame
import time
from .env import RAY_ANGLES


class Renderer:
    def __init__(self, track):
        pygame.display.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((1100, 720))
        pygame.display.set_caption("Racing RL | Track Lab")
        self.font = pygame.font.Font(None, 26)
        self.small = pygame.font.Font(None, 20)
        self.clock = pygame.time.Clock()
        self.track = track
        bounds = np.concatenate((track.left, track.right))
        lo, hi = bounds.min(axis=0), bounds.max(axis=0)
        self.scale = min(1030 / (hi[0]-lo[0]), 570 / (hi[1]-lo[1]))
        self.offset = np.array([550, 365]) - (lo+hi)/2*self.scale

    def pixel(self, p):
        return tuple(np.round(np.asarray(p)*self.scale + self.offset).astype(int))

    def draw(self, env):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
        screen = self.screen
        screen.fill((24, 48, 39))
        left, right = self.track.left, self.track.right
        for i in range(len(left)):
            j = (i+1) % len(left)
            pygame.draw.polygon(screen, (57, 63, 70),
                                [self.pixel(left[i]), self.pixel(left[j]),
                                 self.pixel(right[j]), self.pixel(right[i])])
        for edge in (left, right):
            pygame.draw.lines(screen, (225, 227, 212), True, [
                              self.pixel(p) for p in edge], 2)
        for s in np.arange(0, self.track.length, 5):
            a, _ = self.track.at(s)
            b, _ = self.track.at(s+2)
            pygame.draw.line(screen, (128, 137, 143),
                             self.pixel(a), self.pixel(b), 1)
        pygame.draw.line(screen, (255, 219, 92), self.pixel(
            left[0]), self.pixel(right[0]), 3)
        if len(env.trail) > 1:
            pygame.draw.lines(screen, (100, 162, 225), False,
                              [self.pixel(p) for p in env.trail], 2)
        origin = env.sensor_origin
        for angle, distance in zip(env.heading + RAY_ANGLES, env.rays):
            end = origin + distance*np.array([np.cos(angle), np.sin(angle)])
            color = (255, 104, 75) if distance < 5 else (75, 224, 192)
            pygame.draw.line(screen, color, self.pixel(
                origin), self.pixel(end), 1)
            pygame.draw.circle(screen, color, self.pixel(end), 2)
        forward = np.array([np.cos(env.heading), np.sin(env.heading)])
        side = np.array([-forward[1], forward[0]])
        corners = [env.position + a*1.6*forward + b*0.85*side
                   for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        pygame.draw.polygon(screen, (255, 185, 63), [
                            self.pixel(p) for p in corners])
        pygame.draw.line(screen, (255, 255, 255), self.pixel(env.position),
                         self.pixel(env.position + 1.6*forward), 2)
        pygame.draw.rect(screen, (18, 26, 30), (0, 0, 1100, 54))
        status = (f"{self.track.name.upper()}    {env.speed*3.6:5.1f} km/h    "
                  f"Lap {env.progress/self.track.length*100:5.1f}%    "
                  f"{env.steps*env.config.dt:5.1f}s")
        screen.blit(self.font.render(status, True, (235, 240, 235)), (18, 14))
        pygame.draw.rect(screen, (18, 26, 30), (0, 662, 1100, 58))
        info = env.display_info
        steer, throttle = env.last_action
        detail = (f"Steer {steer:+.2f}   Throttle {throttle:+.2f}   "
                  f"Reward {env.last_reward:+.3f}   Nearest wall {env.rays.min():.1f} m")
        screen.blit(self.small.render(detail, True, (209, 221, 213)), (18, 670))
        context = info.get("context", "Cyan = sensor rays   Red = nearby boundary   Esc = close")
        screen.blit(self.small.render(context, True, (150, 210, 192)), (18, 694))
        if info.get("status"):
            status = info["status"]
            color = ((255, 105, 90) if status.startswith("CRASH") else
                     (100, 236, 155) if status.startswith("LAP") else (255, 218, 108))
            label = self.font.render(status, True, color)
            box = label.get_rect(midtop=(550, 62)).inflate(24, 10)
            pygame.draw.rect(screen, (18, 26, 30), box, border_radius=5)
            screen.blit(label, label.get_rect(center=box.center))
        pygame.display.flip()
        self.clock.tick(max(1, env.render_fps))
        return True

    def close(self):
        pygame.display.quit()


def show_terminal(env, seconds=1.0):
    """Keep the final frame visible while continuing to process window events."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not env.render():
            return False
    return True
