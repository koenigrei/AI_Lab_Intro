import { useEffect, useMemo, useRef, useState, useCallback } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

// ─── Constants ───────────────────────────────────────────────────────────────
// GeoJSON XY coords are tiny (0.003–0.014 units). Scale to ~100-unit scene.
const XY_SCALE = 10_000
// XY is in ~degree units; Z is in real metres. 1 scene unit ≈ 7m, so scale Z down.
const Z_SCALE = 1 / 7
const MAX_RADIUS = 60   // isovist max radius in scene units
const RAY_COUNT = 360

// ─── Types ───────────────────────────────────────────────────────────────────
type V2 = [number, number]
type V3 = [number, number, number]

// ─── Scene centre (set once after data loads) ────────────────────────────────
let cx = 0, cy = 0

function proj(raw: number[]): V3 {
  return [(raw[0] - cx) * XY_SCALE, (raw[1] - cy) * XY_SCALE, (raw[2] ?? 0) * Z_SCALE]
}
function proj2(raw: number[]): V2 {
  return [(raw[0] - cx) * XY_SCALE, (raw[1] - cy) * XY_SCALE]
}

// ─── GeoJSON helpers ─────────────────────────────────────────────────────────
function computeCenter(features: any[]): V2 {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
  for (const f of features) {
    const g = f.geometry
    const verts: number[][] =
      g.type === 'MultiPolygon'    ? g.coordinates.flat(2) :
      g.type === 'Polygon'         ? g.coordinates.flat(1) :
      g.type === 'LineString'      ? g.coordinates :
      g.type === 'MultiLineString' ? g.coordinates.flat(1) : []
    for (const v of verts) {
      if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0]
      if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1]
    }
  }
  return [(minX + maxX) / 2, (minY + maxY) / 2]
}

/** Merge all building faces into one BufferGeometry via fan triangulation. */
function buildBuildingGeo(features: any[]): THREE.BufferGeometry {
  const pos: number[] = []
  for (const f of features) {
    const g = f.geometry
    const polys: number[][][][] =
      g.type === 'MultiPolygon' ? g.coordinates :
      g.type === 'Polygon'      ? [g.coordinates] : []
    for (const poly of polys) {
      const ring = poly[0]
      if (ring.length < 4) continue
      const verts = ring.slice(0, -1).map(proj)  // drop closing vertex
      for (let i = 1; i < verts.length - 1; i++) {
        pos.push(...verts[0], ...verts[i], ...verts[i + 1])
      }
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  geo.computeVertexNormals()
  return geo
}

/** Only base edges (both vertices at z ≈ 0) for 2D ray-casting. */
function extractBaseEdges(features: any[]): [V2, V2][] {
  const edges: [V2, V2][] = []
  for (const f of features) {
    const g = f.geometry
    const polys: number[][][][] =
      g.type === 'MultiPolygon' ? g.coordinates :
      g.type === 'Polygon'      ? [g.coordinates] : []
    for (const poly of polys) {
      const ring = poly[0]
      const verts = ring.slice(0, -1)
      for (let i = 0; i < verts.length; i++) {
        const a = verts[i], b = verts[(i + 1) % verts.length]
        if (a[2] < 0.01 && b[2] < 0.01) {
          edges.push([proj2(a), proj2(b)])
        }
      }
    }
  }
  return edges
}

/** Merge all street lines into one LineSegments geometry. */
function buildStreetGeo(features: any[]): THREE.BufferGeometry {
  const pts: THREE.Vector3[] = []
  for (const f of features) {
    const g = f.geometry
    const lines: number[][][] =
      g.type === 'LineString'      ? [g.coordinates] :
      g.type === 'MultiLineString' ? g.coordinates : []
    for (const line of lines) {
      for (let i = 0; i < line.length - 1; i++) {
        pts.push(
          new THREE.Vector3((line[i][0] - cx) * XY_SCALE,   (line[i][1] - cy) * XY_SCALE,   0.1),
          new THREE.Vector3((line[i+1][0] - cx) * XY_SCALE, (line[i+1][1] - cy) * XY_SCALE, 0.1),
        )
      }
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setFromPoints(pts)
  return geo
}

// ─── Isovist ray-casting ─────────────────────────────────────────────────────
function raySegIntersect(
  ox: number, oy: number, dx: number, dy: number,
  ax: number, ay: number, bx: number, by: number,
): number | null {
  const sdx = bx - ax, sdy = by - ay
  const denom = dx * sdy - dy * sdx
  if (Math.abs(denom) < 1e-10) return null
  const t = ((ax - ox) * sdy - (ay - oy) * sdx) / denom
  const u = ((ax - ox) * dy  - (ay - oy) * dx)  / denom
  if (t > 1e-6 && u >= 0 && u <= 1) return t
  return null
}

function computeIsovist(vx: number, vy: number, edges: [V2, V2][]): V2[] {
  // Pre-filter edges to bounding box around viewpoint for performance
  const r = MAX_RADIUS
  const nearby = edges.filter(([[ax, ay], [bx, by]]) =>
    Math.min(ax, bx) < vx + r && Math.max(ax, bx) > vx - r &&
    Math.min(ay, by) < vy + r && Math.max(ay, by) > vy - r
  )
  const pts: V2[] = []
  for (let i = 0; i < RAY_COUNT; i++) {
    const angle = (i / RAY_COUNT) * Math.PI * 2
    const dx = Math.cos(angle), dy = Math.sin(angle)
    let t = MAX_RADIUS
    for (const [[ax, ay], [bx, by]] of nearby) {
      const hit = raySegIntersect(vx, vy, dx, dy, ax, ay, bx, by)
      if (hit !== null && hit < t) t = hit
    }
    pts.push([vx + dx * t, vy + dy * t])
  }
  return pts
}

function buildIsovistGeo(pts: V2[], vx: number, vy: number): THREE.BufferGeometry {
  const pos: number[] = []
  const n = pts.length
  const z = 0.3
  for (let i = 0; i < n; i++) {
    const next = (i + 1) % n
    pos.push(vx, vy, z, pts[i][0], pts[i][1], z, pts[next][0], pts[next][1], z)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  return geo
}

// ─── Scene component ─────────────────────────────────────────────────────────
function Scene({ buildingFeatures, streetFeatures }: {
  buildingFeatures: any[]
  streetFeatures: any[]
}) {
  const [viewpoint, setViewpoint] = useState<V2 | null>(null)
  const [isovistPts, setIsovistPts] = useState<V2[] | null>(null)
  const downPos = useRef<{ x: number; y: number } | null>(null)

  const bldGeo    = useMemo(() => buildBuildingGeo(buildingFeatures),  [buildingFeatures])
  const strGeo    = useMemo(() => buildStreetGeo(streetFeatures),      [streetFeatures])
  const baseEdges = useMemo(() => extractBaseEdges(buildingFeatures),  [buildingFeatures])

  const isoGeo = useMemo(
    () => viewpoint && isovistPts ? buildIsovistGeo(isovistPts, viewpoint[0], viewpoint[1]) : null,
    [isovistPts, viewpoint],
  )

  const onDown = useCallback((e: any) => {
    downPos.current = { x: e.clientX, y: e.clientY }
  }, [])

  const onClick = useCallback((e: any) => {
    if (!downPos.current) return
    const ddx = e.clientX - downPos.current.x
    const ddy = e.clientY - downPos.current.y
    if (Math.sqrt(ddx * ddx + ddy * ddy) > 5) return  // was a drag
    const { x, y } = e.point
    setViewpoint([x, y])
    setIsovistPts(computeIsovist(x, y, baseEdges))
  }, [baseEdges])

  return (
    <>
      <ambientLight intensity={1.2} />
      <directionalLight
        position={[80, -40, 120]}
        intensity={2}
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-near={1}
        shadow-camera-far={600}
        shadow-camera-left={-150}
        shadow-camera-right={150}
        shadow-camera-top={150}
        shadow-camera-bottom={-150}
      />

      {/* Ground plane */}
      <mesh receiveShadow onPointerDown={onDown} onClick={onClick}>
        <planeGeometry args={[5000, 5000]} />
        <meshStandardMaterial color="#f0ede8" />
      </mesh>

      {/* Buildings — single merged mesh */}
      <mesh geometry={bldGeo} castShadow receiveShadow>
        <meshStandardMaterial color="white" side={THREE.DoubleSide} />
      </mesh>

      {/* Streets */}
      <lineSegments geometry={strGeo}>
        <lineBasicMaterial color="#c8c0b8" />
      </lineSegments>

      {/* Isovist polygon */}
      {isoGeo && (
        <mesh geometry={isoGeo}>
          <meshBasicMaterial
            color="#3b82f6"
            transparent
            opacity={0.4}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Viewpoint marker */}
      {viewpoint && (
        <mesh position={[viewpoint[0], viewpoint[1], 1]} castShadow>
          <sphereGeometry args={[0.8, 16, 16]} />
          <meshBasicMaterial color="#ef4444" />
        </mesh>
      )}

      <OrbitControls makeDefault />
    </>
  )
}

// ─── App ─────────────────────────────────────────────────────────────────────
export default function App() {
  const [bldFeatures, setBldFeatures] = useState<any[] | null>(null)
  const [strFeatures, setStrFeatures] = useState<any[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    Promise.all([
      fetch('./weimar-buildings-3d.geojson').then(r => r.json()),
      fetch('./weimar-streets.geojson').then(r => r.json()),
    ])
      .then(([bld, str]) => {
        const all = [...bld.features, ...str.features];
        [cx, cy] = computeCenter(all)
        setBldFeatures(bld.features)
        setStrFeatures(str.features)
      })
      .catch(e => setError(String(e)))
  }, [])

  if (error) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100vh', color: 'red' }}>
        Error loading data: {error}
      </div>
    )
  }

  if (!bldFeatures || !strFeatures) {
    return (
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100vh', color: '#6b7280', fontSize: 18 }}>
        Loading Weimar…
      </div>
    )
  }

  return (
    <div style={{ width: '100vw', height: '100vh', background: 'white', position: 'relative' }}>
      <Canvas
        shadows
        camera={{ position: [0, -80, 140], up: [0, 0, 1], fov: 50 }}
        gl={{ antialias: true }}
      >
        <color attach="background" args={['white']} />
        <Scene buildingFeatures={bldFeatures} streetFeatures={strFeatures} />
      </Canvas>

      <div style={{
        position: 'absolute', bottom: 16, left: 16,
        background: 'rgba(0,0,0,0.5)', color: 'white',
        fontSize: 13, padding: '8px 12px', borderRadius: 8,
        pointerEvents: 'none',
      }}>
        Click to place isovist · Drag to orbit · Scroll to zoom
      </div>
    </div>
  )
}
