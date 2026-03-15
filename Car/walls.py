import pygame


class Wall:
    def __init__(self, x1, y1, x2, y2):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

    def draw(self, win):
        pygame.draw.line(win, (100, 100, 100),
                         (self.x1, self.y1), (self.x2, self.y2), 4)


def getWalls():
    walls = []
    wall1 = Wall(5, 150, 10, 200)
    wall2 = Wall(10, 200, 27, 250)
    wall3 = Wall(27, 250, 55, 300)
    wall4 = Wall(55, 300, 62, 320)
    wall5 = Wall(62, 320, 80, 370)
    wall6 = Wall(80, 370, 100, 400)
    wall7 = Wall(100, 400, 120, 420)
    wall8 = Wall(120, 420, 180, 480)
    wall9 = Wall(180, 480, 200, 500)
    wall10 = Wall(200, 500, 270, 550)
    wall11 = Wall(270, 550, 350, 560)
    wall12 = Wall(350, 560, 500, 570)
    wall13 = Wall(500, 570, 600, 580)
    wall14 = Wall(600, 580, 700, 580)
    wall15 = Wall(700, 580, 750, 570)
    wall16 = Wall(750, 570, 795, 550)
    wall17 = Wall(795, 550, 820, 530)
    wall18 = Wall(820, 530, 850, 520)
    wall19 = Wall(850, 520, 900, 450)
    wall20 = Wall(900, 450, 920, 400)
    wall21 = Wall(920, 400, 950, 380)
    wall22 = Wall(950, 380, 960, 300)
    wall23 = Wall(960, 300, 970, 200)
    wall24 = Wall(970, 200, 950, 160)
    wall25 = Wall(950, 160, 900, 100)
    wall26 = Wall(900, 100, 800, 20)
    wall27 = Wall(800, 20, 600, 20)
    wall28 = Wall(600, 20, 550, 60)
    wall29 = Wall(550, 60, 510, 90)
    wall30 = Wall(510, 90, 300, 30)
    wall36 = Wall(300, 30, 200, 20)
    wall37 = Wall(200, 20, 100, 50)
    wall38 = Wall(100, 50, 5, 150)
    walls.append(wall1)
    walls.append(wall2)
    walls.append(wall3)
    walls.append(wall4)
    walls.append(wall5)
    walls.append(wall6)
    walls.append(wall7)
    walls.append(wall8)
    walls.append(wall9)
    walls.append(wall10)
    walls.append(wall11)
    walls.append(wall12)
    walls.append(wall13)
    walls.append(wall14)
    walls.append(wall15)
    walls.append(wall16)
    walls.append(wall17)
    walls.append(wall18)
    walls.append(wall19)
    walls.append(wall20)
    walls.append(wall21)
    walls.append(wall22)
    walls.append(wall23)
    walls.append(wall24)
    walls.append(wall25)
    walls.append(wall26)
    walls.append(wall27)
    walls.append(wall28)
    walls.append(wall29)
    walls.append(wall30)
    walls.append(wall36)
    walls.append(wall37)
    walls.append(wall38)
    wall1_0 = Wall(130, 170, 150, 225)
    wall2_0 = Wall(150, 225, 200, 290)
    wall3_0 = Wall(200, 290, 260, 370)
    wall4_0 = Wall(260, 370, 280, 390)
    wall5_0 = Wall(280, 390, 300, 400)
    wall6_0 = Wall(300, 400, 400, 435)
    wall7_0 = Wall(400, 435, 500, 440)
    wall8_0 = Wall(500, 440, 570, 447)
    wall9_0 = Wall(570, 447, 600, 450)
    wall10_0 = Wall(600, 450, 640, 445)
    wall11_0 = Wall(640, 445, 700, 440)
    wall12_0 = Wall(700, 440, 740, 430)
    wall13_0 = Wall(740, 430, 780, 400)
    wall14_0 = Wall(780, 400, 800, 370)
    wall15_0 = Wall(800, 370, 810, 250)
    wall16_0 = Wall(810, 250, 770, 160)
    wall17_0 = Wall(770, 160, 750, 155)
    wall18_0 = Wall(750, 155, 700, 160)
    wall19_0 = Wall(700, 160, 600, 173)
    wall20_0 = Wall(600, 173, 500, 180)
    wall21_0 = Wall(500, 180, 450, 160)
    wall22_0 = Wall(450, 160, 400, 150)
    wall23_0 = Wall(400, 150, 350, 150)
    wall24_0 = Wall(350, 150, 200, 150)
    wall25_0 = Wall(200, 150, 130, 170)

    walls.append(wall1_0)
    walls.append(wall2_0)
    walls.append(wall3_0)
    walls.append(wall4_0)
    walls.append(wall5_0)
    walls.append(wall6_0)
    walls.append(wall7_0)
    walls.append(wall8_0)
    walls.append(wall9_0)
    walls.append(wall10_0)
    walls.append(wall11_0)
    walls.append(wall12_0)
    walls.append(wall13_0)
    walls.append(wall14_0)
    walls.append(wall15_0)
    walls.append(wall16_0)
    walls.append(wall17_0)
    walls.append(wall18_0)
    walls.append(wall19_0)
    walls.append(wall20_0)
    walls.append(wall21_0)
    walls.append(wall22_0)
    walls.append(wall23_0)
    walls.append(wall24_0)
    walls.append(wall25_0)
    return walls


def main():
    pygame.init()
    screen = pygame.display.set_mode((1000, 600))
    pygame.display.set_caption('Walls Demo')

    clock = pygame.time.Clock()

    walls = getWalls()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()

        screen.fill((0, 0, 0))

        for wall in walls:
            wall.draw(screen)

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
