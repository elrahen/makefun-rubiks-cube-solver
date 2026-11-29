// A Rubik's Cube solver that beats the house two-phase baseline by searching
// harder, in more frames, on a fixed budget of work.
//
// The search itself is the kit's two-phase solver (twophase.mjs, derived from
// cubejs; see NOTICE): solve() keeps searching past its first solution for
// shorter ones until a node budget is spent. It counts nodes, never the clock,
// so two executions on the same set write the same bytes.
//
// This program runs that search on the cube as given, and on the same cube
// viewed from each of the 24 whole-cube rotations, each rotation searched
// forward and through its inverse cube. A two-phase search is
// orientation-dependent (its subgroup singles out the U/D axis), so a
// different rotation finds a different, often shorter, solution; every
// rotated solution is mapped back through the inverse face permutation and
// kept only if shorter. The per-search node budget (750,000) was calibrated
// on the kit's practice set: 48 searches a cube, about 18 seconds for the
// whole set of 10 on this machine, well inside the 60-second wall budget.
//
// Budgeted by work only: no clock, no randomness, no environment read beyond
// the input/output directories the harness names, and a fixed rotation order.
// Reads /input/<id>/cube.txt, writes /output/<id>/solution.txt, creating
// /output/<id>/ itself. Runs as `node /bot/main.ts` on Node 22.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

// Nodes each budgeted two-phase search may spend. Fixed for every search.
const NODES_PER_SEARCH = 750000;

// ---------------------------------------------------------------------------
// Whole-cube rotations, from the facelets' 3D geometry.
//
// Each of the 54 facelets has a position on the cube's surface and an outward
// normal (faces U, R, F, D, L, B; rows read as the face is seen from outside,
// U up, F at the bottom of U's picture and at the top of D's). A rotation is
// a signed permutation matrix of determinant +1; it sends each facelet to the
// facelet whose position and normal are the images of its own. The 24
// rotations are the closure of a quarter turn about the x axis and a quarter
// turn about the y axis, generated in a fixed order. Applying a rotation to
// a facelet string also renames its colours by the face permutation, so the
// centres land back on U, R, F, D, L, B and the result names a cube the
// cubie model can read. A move maps through the same face permutation, power
// preserved, and the identity Rot(C + M) == Rot(C) + Rot(M) holds for every
// move M (checked on the practice set while building this entry), so a
// solution of the rotated cube maps back through the inverse permutation.
// ---------------------------------------------------------------------------

const NORMALS = [
  [0, 1, 0],
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
  [-1, 0, 0],
  [0, 0, -1],
];

function faceletGeometry(face, row, col) {
  let pos;
  if (face === 0) pos = [col - 1, 1, row - 1];
  else if (face === 1) pos = [1, 1 - row, 1 - col];
  else if (face === 2) pos = [col - 1, 1 - row, 1];
  else if (face === 3) pos = [col - 1, -1, 1 - row];
  else if (face === 4) pos = [-1, 1 - row, col - 1];
  else pos = [1 - col, 1 - row, -1];
  return { pos, normal: NORMALS[face] };
}

const GEOMETRIES = [];
for (let f = 0; f < 6; f++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) GEOMETRIES.push(faceletGeometry(f, r, c));
  }
}
const geometryKey = (pos, normal) => pos.join(',') + '|' + normal.join(',');
const GEOMETRY_INDEX = new Map(
  GEOMETRIES.map((g, i) => [geometryKey(g.pos, g.normal), i]),
);

function matrixFromColumns(cx, cy, cz) {
  return (v) => [
    v[0] * cx[0] + v[1] * cy[0] + v[2] * cz[0],
    v[0] * cx[1] + v[1] * cy[1] + v[2] * cz[1],
    v[0] * cx[2] + v[1] * cy[2] + v[2] * cz[2],
  ];
}
// Quarter turn about the x axis (y -> z, z -> -y) and about the y axis
// (z -> x, x -> -z), as columns = images of the basis vectors.
const X90 = matrixFromColumns([1, 0, 0], [0, 0, 1], [0, -1, 0]);
const Y90 = matrixFromColumns([0, 0, -1], [0, 1, 0], [1, 0, 0]);
const composeMatrices = (a, b) => (v) => a(b(v));
const matrixKey = (m) =>
  [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]
    .map((v) => m(v).join(','))
    .join(';');

function buildRotations() {
  const matrices = [(v) => v.slice()];
  const seen = new Set([matrixKey(matrices[0])]);
  let grew = true;
  while (grew) {
    grew = false;
    for (const base of matrices.slice()) {
      for (const gen of [X90, Y90]) {
        const next = composeMatrices(gen, base);
        const key = matrixKey(next);
        if (!seen.has(key)) {
          seen.add(key);
          matrices.push(next);
          grew = true;
        }
      }
    }
  }
  return matrices.map((rot) => {
    const perm = new Array(54);
    for (let i = 0; i < 54; i++) {
      const g = GEOMETRIES[i];
      perm[i] = GEOMETRY_INDEX.get(geometryKey(rot(g.pos), rot(g.normal)));
    }
    const facePerm = [];
    for (let f = 0; f < 6; f++) {
      const n = rot(NORMALS[f]);
      facePerm.push(NORMALS.findIndex((m) => m.join() === n.join()));
    }
    const invFacePerm = new Array(6);
    facePerm.forEach((v, i) => {
      invFacePerm[v] = i;
    });
    return {
      applyString(s) {
        const out = new Array(54);
        for (let i = 0; i < 54; i++) {
          out[perm[i]] = FACES[facePerm[FACES.indexOf(s[i])]];
        }
        return out.join('');
      },
      mapMoveBack(m) {
        return invFacePerm[(m / 3) | 0] * 3 + (m % 3);
      },
    };
  });
}

const ROTATIONS = buildRotations();

// The inverse of a cube, in cubie form: the cubie at each position came from
// the position it now occupies, with its orientation negated. Solving the
// inverse cube and inverting its solution (reversed order, each move's power
// inverted) solves the original cube, and the two-phase search treats the
// inverse differently enough that it finds shorter solutions the forward
// search misses, so the inverse is searched in every rotation too.
function inverseCube(cube) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) {
    inv.cp[cube.cp[i]] = i;
    inv.co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[cube.ep[i]] = i;
    inv.eo[cube.ep[i]] = cube.eo[i];
  }
  return inv;
}

function invertMoves(moves) {
  return moves
    .slice()
    .reverse()
    .map((m) => {
      const face = (m / 3) | 0;
      const power = m % 3;
      return face * 3 + (power === 0 ? 2 : power === 2 ? 0 : 1);
    });
}

// ---------------------------------------------------------------------------
// The solver.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();

for (const id of readdirSync(I).sort()) {
  const cube = Cube.fromFacelets(
    readFileSync(join(I, id, 'cube.txt'), 'utf8').trim(),
  );
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);

  // Fallback: the baseline's own first solution on the unrotated cube.
  // It always solves, so `best` is never empty afterwards.
  let best = null;
  const first = solve(cube, { maxLength: 22, first: true });
  if (first.moves !== null) best = first.moves;

  // Budgeted searches, one per whole-cube rotation, shortest wins: each
  // rotation is searched forward and, through its inverse cube, backwards.
  const inverse = inverseCube(cube);
  for (const rot of ROTATIONS) {
    const rotated = Cube.fromFacelets(rot.applyString(cube.toFacelets()));
    if (rotated === null) continue;
    const found = solve(rotated, {
      maxLength: 22,
      nodes: NODES_PER_SEARCH,
      first: false,
    });
    if (found.moves !== null) {
      const back = found.moves.map((m) => rot.mapMoveBack(m));
      if (best === null || back.length < best.length) best = back;
    }
    const rotatedInverse = Cube.fromFacelets(
      rot.applyString(inverse.toFacelets()),
    );
    if (rotatedInverse === null) continue;
    const foundInverse = solve(rotatedInverse, {
      maxLength: 22,
      nodes: NODES_PER_SEARCH,
      first: false,
    });
    if (foundInverse.moves === null) continue;
    const backInverse = invertMoves(
      foundInverse.moves.map((m) => rot.mapMoveBack(m)),
    );
    if (best === null || backInverse.length < best.length) best = backInverse;
  }

  const moves = best ?? [];
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
