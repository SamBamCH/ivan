# The play% box, and what the minutes total really is (2026-11-23)

**Why.** A man's cut history can say he sits a third of his nights when you know he plays tonight; and a man can be a real
toss-up when his history says he always plays. There was no way to say either: the chance came from `projection.cuts` alone
(the page showed it in the minutes hover). Second, the team page called a team balanced at 240 while the World worked
from a larger number.

**What a typed play chance does.** `play` (percent) in `minutes_overrides.csv`, the team page's play% box →
`RosterPlayer.play_override` → `nba_player.p_play` (the hand value only) → `gamesim.world.PlayerIn.p_play` →
`gamesim.stints.Context.side`. It is the share of the worlds the man gets on the floor, and it replaces three things at
once: the whole-night sits his cut history gives him (`sit_draw`), his status's scratch chance (`p_out`), and the worlds
the stint draw never reaches him in (few for a rotation man, more for a short-minute one). On the team taken apart below
a questionable 13-minute man was on the floor in 62% of the worlds, almost all of the gap his status's 35% scratch chance. So:

- the stint draw by itself gets him on in a share `g` of the worlds (measured in the tilt calibration, `calibrate`'s `zero`);
- asked for less than `g`, he sits whole nights in `1 - want / g` of the worlds;
- asked for more, he is flagged to play in `(want - g) / (1 - g)` of the worlds, and in those, if he has not been used by a
  period break, he is one of the five that start the next period (`Stepper(must=)`); from there the usual substitution
  chances run his night.

On a zero-minute man the number is the chance he gets his few minutes (it is also written to `fringe_p`); 0 takes him
out of the draw.

Every reader of the World draws from the pool, so the desk's projection, the generator, the contest sim and the late
swap all get it.

**Checked** on a copy of slate 156723 (BKN, 11-14), 1,000 worlds drawn from the pool after typing the numbers through
the page's own Refigure request:

| man | minutes | typed | on the floor |
|---|---|---|---|
| Bilodeau (35% scratch chance from his status, 21% cut rate) | 13 | 100 | 100% |
| C. Johnson (37% cut rate) | 15 | 100 | 100% |
| Ellis | 16 | 40 | 42% |
| Mann (zero-minute) | 0 | 90 | 94% |
| Nelson (zero-minute) | 0 | 0 | not drawn |
| untouched rotation men (3-7% sits, 8-10% scratch chances) | 16-26 | | 85-86% |

A slate with nothing typed draws exactly as before: the 300 worlds of slate 156723 from its tip record are identical
array for array to the previous code's (88 players, minutes and fantasy points), so no gate was needed for the players
you do not touch.

**The minutes total.** `stints.calibrate` scales the targets of everyone it draws to 240, and the zero-minute men are
among them, each at `fringe_p x fringe_minutes`. BKN that night: rows 240, six fringe men 22, total 262, so every pin was
multiplied by 0.914 before the draw (a 37 became 33.8). The page showed 240 in black. It now shows `240 +22`, red, and
the hover gives the factor; it is black when rows plus fringe make 240. The two ways to get there: lower the rows, or
type the zero-minute men's play% down (0 on all six brings the scale back to 1.0, and the pins are then drawn as typed).
Which is right is a judgment per team: over 20 slates the 34+ minute men were planned at 36.2 and played 33.2, so a
team's pins at 240 with the fringe on top has been closer to what happened than the pins alone.

**Tried and dropped.** A second reading of the pins, "his minutes on the nights he plays" (the tilts solved with the sit
draw on, the expected minutes held at 240): on 20 slates minutes MAE 5.11 against 5.04, fantasy points 7.83 against 7.91,
the 34+ men 0.6 further from what they played. A tie at best on pins that were balanced the other way, so it is not in
the code.

**Not shown.** The typed chance was checked on one team of one slate. The page was checked by sending what its script
sends (every box of every row to `/team/<T>/refigure`) and reading the served HTML; no browser rendered it.
