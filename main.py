import math
import random
import sys
from dataclasses import dataclass

import pygame


# -----------------------
# Config
# -----------------------
SCREEN_WIDTH = 960
SCREEN_HEIGHT = 540
FPS = 60

# Physics
GRAVITY = 2200.0
MOVE_ACCEL = 8000.0
AIR_ACCEL = 4000.0
MAX_SPEED_X = 420.0
JUMP_VELOCITY = -880.0
GROUND_DRAG = 12.0
AIR_DRAG = 1.5
COYOTE_TIME = 0.10  # seconds you can still jump after leaving a ledge
JUMP_BUFFER_TIME = 0.12  # seconds you can press jump before landing

# World generation
CHUNK_WIDTH = 1800
GENERATE_AHEAD = 2.5 * CHUNK_WIDTH
CLEANUP_BEHIND = 2.0 * CHUNK_WIDTH
GROUND_Y_MIN = 320
GROUND_Y_MAX = 440
FLOOR_HEIGHT = 24
DEATH_FALL_TILES = 100
DEATH_FALL_PX = DEATH_FALL_TILES * FLOOR_HEIGHT
GAME_OVER_DELAY = 5.0

RNG_SEED = 1337


# -----------------------
# Helpers
# -----------------------
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float

    @property
    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), int(self.w), int(self.h))


@dataclass
class Fruit:
    x: float
    y: float
    kind: str
    value: int
    radius: int
    color: tuple
    collected: bool = False

    @property
    def pos(self):
        return pygame.Vector2(self.x, self.y)

    @property
    def rect(self):
        r = self.radius
        return pygame.Rect(int(self.x - r), int(self.y - r), int(2 * r), int(2 * r))


class Player:
    def __init__(self, x, y):
        self.pos = pygame.Vector2(x, y)
        self.vel = pygame.Vector2(0, 0)
        self.size = pygame.Vector2(42, 28)  # body box
        self.on_ground = False
        self.coyote_timer = 0.0
        self.jump_buffer = 0.0
        self.facing = 1
        self.last_ground_y = y

    @property
    def rect(self):
        return pygame.Rect(int(self.pos.x), int(self.pos.y), int(self.size.x), int(self.size.y))

    def input(self, keys, dt):
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]

        # horizontal acceleration
        target_dir = 0
        if left:
            target_dir -= 1
        if right:
            target_dir += 1
        if target_dir != 0:
            self.facing = target_dir

        accel = MOVE_ACCEL if self.on_ground else AIR_ACCEL
        self.vel.x += target_dir * accel * dt

        # drag/friction
        drag = GROUND_DRAG if self.on_ground else AIR_DRAG
        self.vel.x -= self.vel.x * drag * dt
        self.vel.x = clamp(self.vel.x, -MAX_SPEED_X, MAX_SPEED_X)

    def queue_jump(self):
        self.jump_buffer = JUMP_BUFFER_TIME

    def try_jump(self):
        if self.coyote_timer > 0.0 and self.jump_buffer > 0.0:
            self.vel.y = JUMP_VELOCITY
            self.on_ground = False
            self.coyote_timer = 0.0
            self.jump_buffer = 0.0

    def simulate(self, dt, platforms):
        # Apply gravity
        self.vel.y += GRAVITY * dt

        # Timers
        self.coyote_timer = max(0.0, self.coyote_timer - dt)
        self.jump_buffer = max(0.0, self.jump_buffer - dt)

        # Integrate horizontal, collide X (AABB)
        self.pos.x += self.vel.x * dt
        collided = False
        r = self.rect
        for p in platforms:
            pr = p.rect
            if r.colliderect(pr):
                if self.vel.x > 0:
                    self.pos.x = pr.left - self.size.x
                elif self.vel.x < 0:
                    self.pos.x = pr.right
                self.vel.x = 0
                collided = True
                r = self.rect
        # Swept vertical collision to avoid missing thin edges
        r = self.rect
        dy = self.vel.y * dt
        new_on_ground = False
        if dy > 0:  # Falling
            target_bottom = r.bottom + dy
            hit_y = None
            for p in platforms:
                pr = p.rect
                # Horizontal overlap and platform within fall path
                if r.right > pr.left and r.left < pr.right and r.bottom <= pr.top < target_bottom:
                    if hit_y is None or pr.top < hit_y:
                        hit_y = pr.top
            if hit_y is not None:
                self.pos.y = hit_y - self.size.y
                self.vel.y = 0
                new_on_ground = True
                self.coyote_timer = COYOTE_TIME
                self.last_ground_y = self.pos.y
            else:
                self.pos.y += dy
        elif dy < 0:  # Rising
            target_top = r.top + dy
            hit_y = None
            for p in platforms:
                pr = p.rect
                if r.right > pr.left and r.left < pr.right and r.top >= pr.bottom > target_top:
                    if hit_y is None or pr.bottom > hit_y:
                        hit_y = pr.bottom
            if hit_y is not None:
                self.pos.y = hit_y
                self.vel.y = 0
            else:
                self.pos.y += dy
        # if dy == 0: keep y as is

        # Update ground state
        if new_on_ground and not self.on_ground:
            # landed, try consuming buffered jump
            self.on_ground = True
            if self.jump_buffer > 0.0:
                self.try_jump()
        else:
            self.on_ground = new_on_ground


class Level:
    def __init__(self):
        self.platforms: list[Platform] = []
        self.fruits: list[Fruit] = []
        self.rng = random.Random(RNG_SEED)
        self.generated_until_x = 0.0

    def _fruit_clear_y(self, x: float, desired_y: float, radius: int, padding: int = 2) -> float:
        # Ensure the fruit sits fully above any platform at this x
        y = desired_y
        for p in self.platforms:
            if p.x - radius <= x <= p.x + p.w + radius:
                top_clear = p.y - radius - padding
                if top_clear < y:
                    y = top_clear
        return y

    def spawn_fruit_cluster(self, x_start, x_end, base_y, density=0.4):
        # Choose fruit types
        kinds = [
            ("apple", 10, 9, (230, 57, 70)),
            ("banana", 15, 8, (250, 210, 60)),
            ("berry", 20, 7, (150, 50, 200)),
            ("lime", 12, 8, (80, 200, 120)),
            ("orange", 18, 9, (255, 140, 0)),
        ]
        x = x_start + 40
        while x < x_end - 40:
            if self.rng.random() < density:
                kind, value, radius, color = self.rng.choice(kinds)
                desired_y = base_y - self.rng.randint(60, 140)
                fx = x + self.rng.randint(-12, 12)
                y = self._fruit_clear_y(fx, desired_y, radius)
                self.fruits.append(Fruit(x=fx, y=y, kind=kind, value=value, radius=radius, color=color))
            x += self.rng.randint(60, 140)

    def generate_until(self, target_x):
        # Generate continuous floor segments with gaps, plus floating platforms
        while self.generated_until_x < target_x:
            # Decide floor or gap
            is_gap = self.rng.random() < 0.22
            if is_gap:
                gap_w = self.rng.randint(160, 320)
                self.generated_until_x += gap_w
            else:
                seg_w = self.rng.randint(220, 560)
                ground_y = self.rng.randint(GROUND_Y_MIN, GROUND_Y_MAX)
                self.platforms.append(Platform(self.generated_until_x, ground_y, seg_w, FLOOR_HEIGHT))

                # Occasionally place a higher platform within this segment
                if self.rng.random() < 0.65:
                    plat_w = self.rng.randint(120, 260)
                    plat_x = self.generated_until_x + self.rng.randint(20, max(21, seg_w - plat_w - 20))
                    plat_y = ground_y - self.rng.randint(80, 180)
                    self.platforms.append(Platform(plat_x, plat_y, plat_w, FLOOR_HEIGHT))

                # Spawn fruit above this segment
                self.spawn_fruit_cluster(self.generated_until_x, self.generated_until_x + seg_w, ground_y)

                self.generated_until_x += seg_w

            # Add small random step-ups/down between segments for variety
            if self.rng.random() < 0.15:
                step_w = self.rng.randint(80, 130)
                step_h = self.rng.randint(20, 60)
                step_y = self.rng.randint(GROUND_Y_MIN, GROUND_Y_MAX - step_h)
                self.platforms.append(Platform(self.generated_until_x, step_y, step_w, step_h))
                self.spawn_fruit_cluster(self.generated_until_x, self.generated_until_x + step_w, step_y + step_h)
                self.generated_until_x += step_w

    def cleanup(self, min_x):
        self.platforms = [p for p in self.platforms if p.x + p.w > min_x]
        self.fruits = [f for f in self.fruits if (f.x + f.radius > min_x) and not f.collected]


class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Capybara Fruit Run")
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 28)
        self.big_font = pygame.font.SysFont(None, 44)

        self.level = Level()
        # Initial flat ground to stand on
        self.level.platforms.append(Platform(-1000, 440, 2000, FLOOR_HEIGHT))
        self.level.generated_until_x = 1000

        self.player = Player(100, 200)
        self.score = 0
        self.fruits_collected = 0
        self.camera_x = 0.0
        self.camera_y = 0.0
        self.running = True
        self.pause = False
        self.game_over = False
        self.game_over_timer = 0.0
        # AI control override flags (used by training script)
        self.ai_control = False
        self.ai_left = False
        self.ai_right = False
        self.ai_jump = False

    def world_to_screen(self, x, y):
        return int(x - self.camera_x), int(y - self.camera_y)

    def update_camera(self, dt):
        # Track player with a simple horizontal camera
        target_cx = self.player.pos.x - SCREEN_WIDTH * 0.4
        self.camera_x += (target_cx - self.camera_x) * clamp(10 * dt, 0, 1)

        # Gentle vertical follow with deadzone
        target_cy = self.player.pos.y - SCREEN_HEIGHT * 0.5
        self.camera_y += (target_cy - self.camera_y) * clamp(5 * dt, 0, 1)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    self.running = False
                if event.key == pygame.K_p and not self.game_over:
                    self.pause = not self.pause
                if event.key in (pygame.K_SPACE, pygame.K_w, pygame.K_UP):
                    self.player.queue_jump()
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if self.game_over:
                        self.reset()

    def trigger_game_over(self):
        if not self.game_over:
            self.game_over = True
            self.game_over_timer = GAME_OVER_DELAY
            self.pause = False

    def reset(self):
        # Recreate level and player while keeping window and fonts
        self.level = Level()
        self.level.platforms.append(Platform(-1000, 440, 2000, FLOOR_HEIGHT))
        self.level.generated_until_x = 1000
        self.player = Player(100, 200)
        self.score = 0
        self.fruits_collected = 0
        self.camera_x = 0.0
        self.camera_y = 0.0
        self.pause = False
        self.game_over = False
        self.game_over_timer = 0.0

    def game_step(self, dt):
        if self.ai_control:
            # Build a minimal key map for the controls we use
            keys = {
                pygame.K_LEFT: self.ai_left,
                pygame.K_a: self.ai_left,
                pygame.K_RIGHT: self.ai_right,
                pygame.K_d: self.ai_right,
            }
            if self.ai_jump:
                self.player.queue_jump()
        else:
            keys = pygame.key.get_pressed()
        self.player.input(keys, dt)
        self.player.try_jump()

        # Generate level ahead of player
        self.level.generate_until(self.player.pos.x + GENERATE_AHEAD)
        self.level.cleanup(self.player.pos.x - CLEANUP_BEHIND)

        self.player.simulate(dt, self.level.platforms)

        # Fruit collection
        pr = self.player.rect
        for f in self.level.fruits:
            if not f.collected and pr.colliderect(f.rect):
                f.collected = True
                self.score += f.value
                self.fruits_collected += 1

        self.update_camera(dt)

        # Death condition: fell more than threshold below last ground contact
        if (not self.player.on_ground) and (self.player.pos.y - self.player.last_ground_y > DEATH_FALL_PX):
            self.trigger_game_over()

    def get_observation(self):
        # Compact observation vector for agents
        p = self.player
        px, py = p.pos.x, p.pos.y
        pr = p.rect

        # Platform directly under feet and nearest ahead
        platform_under = None
        nearest_plat_dx = 500.0
        nearest_plat_dy = 0.0
        for plat in self.level.platforms:
            r = plat.rect
            if pr.right > r.left and pr.left < r.right:
                if abs(r.top - (py + p.size.y)) <= 2:
                    platform_under = plat
            if r.left >= pr.right:
                dx = r.left - pr.right
                dy = r.top - (py + p.size.y)
                if dx < nearest_plat_dx:
                    nearest_plat_dx = dx
                    nearest_plat_dy = dy
        if platform_under is not None:
            under_end_dx = (platform_under.x + platform_under.w) - pr.right
        else:
            under_end_dx = 0.0

        # Nearest fruit ahead
        fruit_dx = 500.0
        fruit_dy = 0.0
        for f in self.level.fruits:
            if f.collected:
                continue
            if f.x >= pr.right:
                dx = f.x - pr.right
                dy = f.y - (py + p.size.y)
                if dx < fruit_dx:
                    fruit_dx = dx
                    fruit_dy = dy

        vx = p.vel.x / MAX_SPEED_X
        vy = p.vel.y / max(1.0, abs(JUMP_VELOCITY))
        on_ground = 1.0 if p.on_ground else 0.0
        obs = [
            vx,
            vy,
            on_ground,
            clamp(under_end_dx / 400.0, -1.0, 1.0),
            clamp(nearest_plat_dx / 400.0, -1.0, 1.0),
            clamp(nearest_plat_dy / 200.0, -1.0, 1.0),
            clamp(fruit_dx / 400.0, -1.0, 1.0),
            clamp(fruit_dy / 200.0, -1.0, 1.0),
        ]
        return obs

    def draw_capybara(self, surf, rect):
        # Draw a stylized capybara using simple shapes
        x, y, w, h = rect
        body_color = (150, 110, 80)
        ear_color = (120, 85, 60)
        nose_color = (50, 40, 35)

        # Body (rounded rect)
        pygame.draw.rect(surf, body_color, (x, y, w, h), border_radius=10)
        # Head bump
        head_w = int(w * 0.45)
        head_h = int(h * 0.9)
        head_x = x + (w - head_w) if self.player.facing > 0 else x
        pygame.draw.ellipse(surf, body_color, (head_x - 6 if self.player.facing > 0 else head_x - 2, y - 2, head_w, head_h))
        # Ear
        ear_w = int(w * 0.18)
        ear_h = int(h * 0.25)
        ear_x = head_x + (head_w - ear_w) * (0.75 if self.player.facing > 0 else 0.05)
        ear_y = y - int(h * 0.15)
        pygame.draw.ellipse(surf, ear_color, (ear_x, ear_y, ear_w, ear_h))
        # Nose
        nose_x = head_x + (head_w - 6) if self.player.facing > 0 else head_x - 6
        nose_y = y + int(h * 0.45)
        pygame.draw.circle(surf, nose_color, (int(nose_x), int(nose_y)), 4)
        # Feet
        foot_w = int(w * 0.18)
        foot_h = int(h * 0.25)
        pygame.draw.ellipse(surf, (100, 70, 50), (x + 4, y + h - foot_h // 2, foot_w, foot_h))
        pygame.draw.ellipse(surf, (100, 70, 50), (x + w - foot_w - 4, y + h - foot_h // 2, foot_w, foot_h))

    def draw(self):
        self.screen.fill((40, 60, 90))

        # Parallax sky stripes
        cam = self.camera_x
        w = SCREEN_WIDTH
        for i, color in enumerate([(45, 70, 105), (50, 78, 120), (55, 86, 135)]):
            ox = int((-cam * (0.1 + i * 0.05)) % w)
            pygame.draw.rect(self.screen, color, (ox - w, 0, w, SCREEN_HEIGHT))
            pygame.draw.rect(self.screen, color, (ox, 0, w, SCREEN_HEIGHT))

        # Draw platforms and fruits
        for p in self.level.platforms:
            sx, sy = self.world_to_screen(p.x, p.y)
            pygame.draw.rect(self.screen, (90, 120, 90), (sx, sy, p.w, p.h))
            pygame.draw.rect(self.screen, (70, 95, 70), (sx, sy + p.h - 6, p.w, 6))

        for f in self.level.fruits:
            if f.collected:
                continue
            sx, sy = self.world_to_screen(f.x, f.y)
            pygame.draw.circle(self.screen, f.color, (sx, sy), f.radius)
            # little shine
            pygame.draw.circle(self.screen, (255, 255, 255), (sx - f.radius // 3, sy - f.radius // 3), max(2, f.radius // 4))

        # Draw player
        pr = self.player.rect
        sx, sy = self.world_to_screen(pr.x, pr.y)
        self.draw_capybara(self.screen, (sx, sy, pr.w, pr.h))

        # UI
        hud = self.font.render(f"Score: {self.score}   Fruits: {self.fruits_collected}", True, (240, 240, 240))
        self.screen.blit(hud, (14, 12))

        if self.pause:
            label = self.big_font.render("Paused - press P to resume", True, (255, 255, 255))
            self.screen.blit(label, (SCREEN_WIDTH // 2 - label.get_width() // 2, 20))

        if self.game_over:
            overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 170))
            self.screen.blit(overlay, (0, 0))

            title = self.big_font.render("Game Over", True, (255, 255, 255))
            final = self.font.render(f"Final Score: {self.score}", True, (230, 230, 230))
            secs = max(0, math.ceil(self.game_over_timer))
            closing = self.font.render(f"Closing in {secs}s...", True, (200, 200, 200))
            cx = SCREEN_WIDTH // 2
            cy = SCREEN_HEIGHT // 2
            self.screen.blit(title, (cx - title.get_width() // 2, cy - 40))
            self.screen.blit(final, (cx - final.get_width() // 2, cy + 2))
            self.screen.blit(closing, (cx - closing.get_width() // 2, cy + 28))

        pygame.display.flip()

    def run(self):
        # Warm up generation
        self.level.generate_until(GENERATE_AHEAD)

        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            self.handle_events()
            if self.game_over:
                self.game_over_timer -= dt
                if self.game_over_timer <= 0.0:
                    self.running = False
            elif not self.pause:
                self.game_step(dt)
            self.draw()

        pygame.quit()


def main():
    try:
        Game().run()
    except Exception as e:
        pygame.quit()
        raise e


if __name__ == "__main__":
    main()
