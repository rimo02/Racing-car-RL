import pygame
from collections import namedtuple
import math
from walls import getWalls


class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class Car:
    def __init__(self, x, y):
        self.pt = Point(x, y)
        self.x = x
        self.y = y
        self.width = 40
        self.height = 80
        self.org_image = pygame.image.load('./car.png').convert()
        self.org_image = pygame.transform.scale(
            self.org_image, (self.height, self.width))
        self.image = self.org_image
        self.image.set_colorkey((0, 0, 0))
        self.rect = self.image.get_rect().move(self.x, self.y)
        self.angle = math.radians(180)
        self.rotated_angle = self.angle
        self.xvel = 0
        self.yvel = 0
        self.maxvel = 15
        self.dvel = 1
        self.vel = 0

        self.pt1 = Point(self.pt.x-self.width/2, self.pt.y -
                         self.height/2)  # top left
        self.pt2 = Point(self.pt.x+self.width/2, self.pt.y -
                         self.height/2)  # top right
        self.pt3 = Point(self.pt.x-self.width/2, self.pt.y +
                         self.height/2)  # bottom left
        self.pt4 = Point(self.pt.x-self.width/2, self.pt.y +
                         self.height/2)  # bottom right

        self.p1 = self.pt1
        self.p2 = self.pt2
        self.p3 = self.pt3
        self.p4 = self.pt4
        self.dist = []

    def reset(self):
        pass

    def accelerate(self, dvel):
        dvel += 2
        self.vel += dvel

        if self.vel > self.maxvel:
            self.vel = self.maxvel

        if self.vel < -self.maxvel:
            self.vel = -self.maxvel

    def turn(self, dir):
        self.rotated_angle = self.rotated_angle + dir * math.radians(30)

    def rotate(self, origin, point, angle):
        px = origin.x + math.cos(angle) * (point.x -
                                           origin.x) + math.sin(point.y - origin.y)
        py = origin.x - math.sin(angle) * (point.x -
                                           origin.x) + math.cos(point.y - origin.y)
        point = Point(px, py)
        return point

    def rotatecar(self, pt1, pt2, pt3, pt4, angle):
        carcentre = Point((pt1.x+pt3.x)/2, (pt1.y+pt3.y)/2)
        pt1 = self.rotate(carcentre, pt1, angle)
        pt2 = self.rotate(carcentre, pt2, angle)
        pt3 = self.rotate(carcentre, pt3, angle)
        pt4 = self.rotate(carcentre, pt4, angle)

        return pt1, pt2, pt3, pt4

    def action(self, choice):
        if choice == 0:
            pass
        elif choice == 1:
            self.accelerate(self.dvel)
        elif choice == 2:
            self.accelerate(-self.dvel)
        elif choice == 3:
            self.turn(1)
        elif choice == 4:
            self.turn(-1)
        elif choice == 5:
            self.accelerate(self.dvel)
            self.turn(1)
        elif choice == 6:
            self.accelerate(self.dvel)
            self.turn(-1)
        elif choice == 7:
            self.accelerate(-self.dvel)
            self.turn(1)
        elif choice == 8:
            self.accelerate(-self.dvel)
            self.turn(-1)

    def update(self):
        self.angle = self.rotated_angle

        vel_vec = self.rotate(Point(0, 0), Point(0, self.vel), self.angle)
        self.xvel, self.yvel = vel_vec.x, vel_vec.y

        self.x += self.xvel
        self.y += self.yvel

        self.rect.center = self.x, self.y

        self.pt1 = Point(self.pt1.x+self.xvel, self.pt1.y+self.yvel)
        self.pt2 = Point(self.pt2.x+self.xvel, self.pt2.y+self.yvel)
        self.pt3 = Point(self.pt3.x+self.xvel, self.pt3.y+self.yvel)
        self.pt4 = Point(self.pt4.x+self.xvel, self.pt4.y+self.yvel)

        self.p1, self.p2, self.p3, self.p4 = self.rotatecar(
            self.pt1, self.pt2, self.pt3, self.pt4, self.rotated_angle)
        self.image = pygame.transform.rotate(
            self.org_image, self.rotated_angle * 180 / math.pi)
        x, y = self.rect.center
        self.rect = self.image.get_rect()
        self.rect.center = (x, y)

    def draw(self, win):
        win.blit(self.image, self.rect)
