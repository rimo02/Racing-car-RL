import pygame
from collections import namedtuple
import math
from walls import getWalls
from car import Car


class CarGame:
    def __init__(self, w=1000, h=600):
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Racing Car Game')
        self.track = pygame.image.load('./track.png')
        self.track = pygame.transform.scale(self.track, (self.w, self.h))
        self.track_rect = self.track.get_rect().move(0, 0)
        self.score = 0
        self.running = True
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.display.fill((0, 0, 0))
        self.car = Car(100, 300)
        self.walls = getWalls()

    def step(self, action):
        done = False
        self.car.action(action)
        self.car.update()

    def handle_events(self):
        action = 0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    action = 1
                elif event.key == pygame.K_2:
                    action = 2
                if event.key == pygame.K_3:
                    action = 3
                if event.key == pygame.K_4:
                    action = 4
        return action

    def render(self):
        self.display.fill((0, 0, 0))
        self.display.blit(self.track, self.track_rect)
        self.car.draw(self.display)
        pygame.display.update()

    def run(self):
        while self.running:
            action = self.handle_events()
            self.step(action)
            self.render()
            self.clock.tick(60)


if __name__ == "__main__":
    game = CarGame()
    game.run()
