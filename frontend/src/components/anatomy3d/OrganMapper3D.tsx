import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { Eye, EyeOff, RotateCcw, Pause, Play, Crosshair, Maximize2, Minimize2 } from 'lucide-react';

interface Props {
  predictedOrigin: string | null;
  observedSite: string;
}

type SystemKey = 'skeletal' | 'respiratory' | 'digestive' | 'urogenital' | 'lymphatic';

interface OrganSpec {
  label: string;
  system: SystemKey;
  /** Case-insensitive substrings matched against Z-Anatomy GLB mesh names */
  meshKeywords: string[];
  /** Fallback offset relative to normalized body center [x, y, z] if mesh not found */
  fallbackPos: [number, number, number];
}

const ORGAN_SPECS: Record<string, OrganSpec> = {
  LUAD: {
    label: 'Lung (LUAD)',
    system: 'respiratory',
    meshKeywords: ['lobe of right lung', 'lobe of left lung', 'bronchus'],
    fallbackPos: [-0.14, 0.34, 0.04],
  },
  LUSC: {
    label: 'Lung (LUSC)',
    system: 'respiratory',
    meshKeywords: ['lobe of left lung', 'lobe of right lung', 'trachea'],
    fallbackPos: [0.14, 0.34, 0.04],
  },
  Lung: {
    label: 'Lung',
    system: 'respiratory',
    meshKeywords: ['lobe of right lung', 'lobe of left lung'],
    fallbackPos: [-0.14, 0.34, 0.04],
  },
  LIHC: {
    label: 'Liver (LIHC)',
    system: 'digestive',
    meshKeywords: ['liver', 'segment of liver'],
    fallbackPos: [-0.12, 0.14, 0.08],
  },
  Liver: {
    label: 'Liver',
    system: 'digestive',
    meshKeywords: ['liver', 'segment of liver'],
    fallbackPos: [-0.12, 0.14, 0.08],
  },
  STAD: {
    label: 'Stomach (STAD)',
    system: 'digestive',
    meshKeywords: ['stomach'],
    fallbackPos: [0.1, 0.12, 0.08],
  },
  PAAD: {
    label: 'Pancreas (PAAD)',
    system: 'digestive',
    meshKeywords: ['pancreas', 'pancreatic'],
    fallbackPos: [0.02, 0.08, 0.02],
  },
  COAD: {
    label: 'Colon (COAD)',
    system: 'digestive',
    meshKeywords: ['colon'],
    fallbackPos: [-0.1, -0.06, 0.09],
  },
  COADREAD: {
    label: 'Colorectal (COADREAD)',
    system: 'digestive',
    meshKeywords: ['colon', 'sigmoid'],
    fallbackPos: [-0.08, -0.08, 0.09],
  },
  READ: {
    label: 'Rectum (READ)',
    system: 'digestive',
    meshKeywords: ['sigmoid colon'],
    fallbackPos: [0.0, -0.18, 0.04],
  },
  ESCA: {
    label: 'Esophagus (ESCA)',
    system: 'digestive',
    meshKeywords: ['oesophagus'],
    fallbackPos: [0.0, 0.32, -0.02],
  },
  HNSC: {
    label: 'Head & Neck (HNSC)',
    system: 'respiratory',
    meshKeywords: ['pharynx', 'tongue', 'parotid'],
    fallbackPos: [0.0, 0.62, 0.05],
  },
  THCA: {
    label: 'Thyroid (THCA)',
    system: 'urogenital',
    meshKeywords: ['thyroid gland'],
    fallbackPos: [0.0, 0.52, 0.06],
  },
  KIRC: {
    label: 'Kidney (KIRC)',
    system: 'urogenital',
    meshKeywords: ['left kidney', 'right kidney'],
    fallbackPos: [-0.11, 0.04, -0.06],
  },
  KIRP: {
    label: 'Kidney (KIRP)',
    system: 'urogenital',
    meshKeywords: ['right kidney', 'left kidney'],
    fallbackPos: [0.11, 0.04, -0.06],
  },
  BLCA: {
    label: 'Bladder (BLCA)',
    system: 'urogenital',
    meshKeywords: ['urinary bladder'],
    fallbackPos: [0.0, -0.22, 0.08],
  },
  PRAD: {
    label: 'Prostate (PRAD)',
    system: 'urogenital',
    meshKeywords: ['prostate'],
    fallbackPos: [0.0, -0.27, 0.06],
  },
  OV: {
    label: 'Ovary / Pelvis (OV)',
    system: 'urogenital',
    meshKeywords: ['urinary bladder', 'uterus', 'ovary'],
    fallbackPos: [0.09, -0.22, 0.05],
  },
  UCEC: {
    label: 'Uterus / Pelvis (UCEC)',
    system: 'urogenital',
    meshKeywords: ['urinary bladder', 'uterus'],
    fallbackPos: [0.0, -0.21, 0.04],
  },
  GBM: {
    label: 'Brain (GBM)',
    system: 'skeletal',
    meshKeywords: ['frontal bone', 'parietal bone'],
    fallbackPos: [0.0, 0.78, 0.02],
  },
  LGG: {
    label: 'Brain (LGG)',
    system: 'skeletal',
    meshKeywords: ['frontal bone', 'parietal bone'],
    fallbackPos: [0.0, 0.78, 0.02],
  },
  Brain: {
    label: 'Brain / CNS',
    system: 'skeletal',
    meshKeywords: ['frontal bone', 'parietal bone'],
    fallbackPos: [0.0, 0.78, 0.02],
  },
  BRCA: {
    label: 'Breast (BRCA)',
    system: 'skeletal',
    meshKeywords: ['sternum', 'rib'],
    fallbackPos: [-0.14, 0.28, 0.16],
  },
  SKCM: {
    label: 'Skin / Melanoma (SKCM)',
    system: 'skeletal',
    meshKeywords: ['clavicle', 'humerus'],
    fallbackPos: [0.24, 0.28, 0.05],
  },
  LymphNode: {
    label: 'Lymph Node',
    system: 'lymphatic',
    meshKeywords: ['cervical nodes', 'axillary nodes', 'thymus'],
    fallbackPos: [0.1, 0.44, 0.06],
  },
};

function resolveOrganSpec(key: string): OrganSpec {
  if (ORGAN_SPECS[key]) return ORGAN_SPECS[key];
  const upper = key.toUpperCase();
  for (const [k, v] of Object.entries(ORGAN_SPECS)) {
    if (upper.includes(k.toUpperCase())) return v;
  }
  return {
    label: key || 'Unknown Site',
    system: 'digestive',
    meshKeywords: [],
    fallbackPos: [0.15, 0.05, 0.1],
  };
}

function matchesKeywords(meshName: string, keywords: string[]): boolean {
  if (!keywords.length || !meshName) return false;
  const lower = meshName.toLowerCase();
  return keywords.some((kw) => lower.includes(kw.toLowerCase()));
}

const SYSTEM_FILES: { key: SystemKey; label: string; url: string }[] = [
  { key: 'skeletal', label: 'Skeleton', url: '/models/skeletal.glb' },
  { key: 'respiratory', label: 'Lungs', url: '/models/respiratory.glb' },
  { key: 'digestive', label: 'Digestive', url: '/models/digestive.glb' },
  { key: 'urogenital', label: 'Urogenital', url: '/models/urogenital.glb' },
  { key: 'lymphatic', label: 'Lymphatic', url: '/models/lymphatic.glb' },
];

export function OrganMapper3D({ predictedOrigin, observedSite }: Props) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const viewerWrapRef = useRef<HTMLDivElement | null>(null);

  const [visibleSystems, setVisibleSystems] = useState<Record<SystemKey, boolean>>({
    skeletal: true,
    respiratory: true,
    digestive: true,
    urogenital: false,
    lymphatic: false,
  });
  const [autoRotate, setAutoRotate] = useState(true);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [loadedCount, setLoadedCount] = useState(0);
  const [hoveredPart, setHoveredPart] = useState<string | null>(null);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(document.fullscreenElement === viewerWrapRef.current);
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleFullscreen = () => {
    const el = viewerWrapRef.current;
    if (!el) return;
    if (document.fullscreenElement === el) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  };

  const systemGroupsRef = useRef<Partial<Record<SystemKey, THREE.Group>>>({});
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const autoRotateRef = useRef(autoRotate);
  autoRotateRef.current = autoRotate;

  const originSpec = useMemo(
    () => (predictedOrigin ? resolveOrganSpec(predictedOrigin) : null),
    [predictedOrigin]
  );
  const biopsySpec = useMemo(
    () => resolveOrganSpec(observedSite || 'Liver'),
    [observedSite]
  );

  // Sync system visibility without reloading GLBs
  useEffect(() => {
    for (const { key } of SYSTEM_FILES) {
      const grp = systemGroupsRef.current[key];
      if (grp) grp.visible = visibleSystems[key];
    }
  }, [visibleSystems]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let disposed = false;
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x040406);

    const camera = new THREE.PerspectiveCamera(36, width / height, 0.05, 50);
    camera.position.set(0.45, 0.18, 1.85);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.enablePan = true;
    controls.screenSpacePanning = true;
    controls.zoomToCursor = true;
    controls.minDistance = 0.18;
    controls.maxDistance = 6.0;
    controls.target.set(0, 0.06, 0);
    controlsRef.current = controls;

    // Studio rim lighting for crisp dark anatomical visibility
    scene.add(new THREE.AmbientLight(0xffffff, 1.0));
    scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x1e293b, 0.85));
    const keyLight = new THREE.DirectionalLight(0xf1f5f9, 2.0);
    keyLight.position.set(2.5, 3.5, 3.0);
    scene.add(keyLight);

    const frontFill = new THREE.DirectionalLight(0xe2e8f0, 0.9);
    frontFill.position.set(0, 0.6, 3.0);
    scene.add(frontFill);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.25);
    rimLight.position.set(-2.5, 1.5, -2.5);
    scene.add(rimLight);

    const bottomFill = new THREE.DirectionalLight(0x10b981, 0.35);
    bottomFill.position.set(0, -2.5, 1.5);
    scene.add(bottomFill);

    // Subtle floor grid ring for 3D spatial grounding
    const gridRing = new THREE.PolarGridHelper(0.75, 12, 6, 64, 0x1e293b, 0x0f172a);
    gridRing.position.set(0, -0.92, 0);
    scene.add(gridRing);

    const anatomyRoot = new THREE.Group();
    scene.add(anatomyRoot);

    const overlayGroup = new THREE.Group();
    anatomyRoot.add(overlayGroup);

    // Z-Anatomy models are ~1.7m tall in Y-up meters; center around Y=0.85 -> scale cleanly
    const normalizedCenter = new THREE.Vector3(0, -0.88, 0);

    const skeletalBaseMat = new THREE.MeshPhysicalMaterial({
      color: 0x94a3b8,
      emissive: 0x1e293b,
      emissiveIntensity: 0.45,
      transparent: true,
      opacity: 0.34,
      roughness: 0.45,
      metalness: 0.12,
      depthWrite: false,
    });

    const organGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0x64748b,
      emissive: 0x0f172a,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.48,
      roughness: 0.28,
      metalness: 0.08,
      depthWrite: false,
    });

    const originMat = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x059669,
      emissiveIntensity: 0.85,
      roughness: 0.25,
      metalness: 0.15,
    });

    const biopsyMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0xd97706,
      emissiveIntensity: 0.85,
      roughness: 0.25,
      metalness: 0.15,
    });

    const originPoints: THREE.Vector3[] = [];
    const biopsyPoints: THREE.Vector3[] = [];
    const interactiveMeshes: THREE.Mesh[] = [];
    let travelerMesh: THREE.Mesh | null = null;
    let activeCurve: THREE.QuadraticBezierCurve3 | null = null;
    let originWorldAnchor = new THREE.Vector3(...(originSpec?.fallbackPos ?? [0, 0.3, 0]));
    let biopsyWorldAnchor = new THREE.Vector3(...biopsySpec.fallbackPos);

    const rebuildOverlay = () => {
      overlayGroup.clear();
      travelerMesh = null;
      activeCurve = null;

      if (originPoints.length > 0) {
        const avg = new THREE.Vector3();
        originPoints.forEach((p) => avg.add(p));
        avg.divideScalar(originPoints.length);
        originWorldAnchor = avg;
      } else if (originSpec) {
        originWorldAnchor = new THREE.Vector3(...originSpec.fallbackPos);
      }

      if (biopsyPoints.length > 0) {
        const avg = new THREE.Vector3();
        biopsyPoints.forEach((p) => avg.add(p));
        avg.divideScalar(biopsyPoints.length);
        biopsyWorldAnchor = avg;
      } else {
        biopsyWorldAnchor = new THREE.Vector3(...biopsySpec.fallbackPos);
      }

      // Biopsy beacon sphere
      const biopsyBeacon = new THREE.Mesh(
        new THREE.SphereGeometry(0.022, 20, 20),
        new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
      );
      biopsyBeacon.position.copy(biopsyWorldAnchor);
      overlayGroup.add(biopsyBeacon);

      if (originSpec) {
        const originBeacon = new THREE.Mesh(
          new THREE.SphereGeometry(0.026, 20, 20),
          new THREE.MeshBasicMaterial({ color: 0x34d399 })
        );
        originBeacon.position.copy(originWorldAnchor);
        overlayGroup.add(originBeacon);

        // Metastatic tropism arc connecting Origin -> Biopsy
        const mid = originWorldAnchor.clone().add(biopsyWorldAnchor).multiplyScalar(0.5);
        const dist = originWorldAnchor.distanceTo(biopsyWorldAnchor);
        mid.z += Math.max(0.18, dist * 0.42);

        const curve = new THREE.QuadraticBezierCurve3(originWorldAnchor, mid, biopsyWorldAnchor);
        activeCurve = curve;

        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 44, 0.0055, 8, false),
          new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.72,
          })
        );
        overlayGroup.add(tube);

        travelerMesh = new THREE.Mesh(
          new THREE.SphereGeometry(0.014, 16, 16),
          new THREE.MeshBasicMaterial({ color: 0x34d399 })
        );
        overlayGroup.add(travelerMesh);
      }
    };

    const loader = new GLTFLoader();
    let doneCount = 0;

    SYSTEM_FILES.forEach(({ key, url }) => {
      loader.load(
        url,
        (gltf) => {
          if (disposed) return;
          const sysGroup = gltf.scene;
          sysGroup.position.copy(normalizedCenter);
          sysGroup.visible = visibleSystems[key];
          sysGroup.updateMatrixWorld(true);

          sysGroup.traverse((obj) => {
            if (!(obj instanceof THREE.Mesh)) return;
            const name = obj.name || '';
            const isOrigin = originSpec ? matchesKeywords(name, originSpec.meshKeywords) : false;
            const isBiopsy = matchesKeywords(name, biopsySpec.meshKeywords);

            if (isOrigin) {
              obj.material = originMat;
              obj.renderOrder = 2;
              const box = new THREE.Box3().setFromObject(obj);
              const center = new THREE.Vector3();
              box.getCenter(center);
              originPoints.push(center);
            } else if (isBiopsy) {
              obj.material = biopsyMat;
              obj.renderOrder = 2;
              const box = new THREE.Box3().setFromObject(obj);
              const center = new THREE.Vector3();
              box.getCenter(center);
              biopsyPoints.push(center);
            } else {
              obj.material = key === 'skeletal' ? skeletalBaseMat : organGlassMat;
            }

            if (key !== 'skeletal') {
              interactiveMeshes.push(obj);
            }
          });

          anatomyRoot.add(sysGroup);
          systemGroupsRef.current[key] = sysGroup;
          doneCount += 1;
          setLoadedCount(doneCount);
          rebuildOverlay();
        },
        undefined,
        () => {
          if (disposed) return;
          doneCount += 1;
          setLoadedCount(doneCount);
        }
      );
    });

    // Raycaster for hover inspection
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(interactiveMeshes, false);
      if (hits.length > 0 && hits[0].object.name) {
        setHoveredPart(hits[0].object.name);
      } else {
        setHoveredPart(null);
      }
    };
    renderer.domElement.addEventListener('pointermove', onPointerMove);

    const onDoubleClick = (e: MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(anatomyRoot.children, true);
      if (hits.length > 0) {
        controls.target.copy(hits[0].point);
        controls.update();
      }
    };
    renderer.domElement.addEventListener('dblclick', onDoubleClick);

    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      if (autoRotateRef.current) {
        anatomyRoot.rotation.y += 0.0028;
      }

      if (travelerMesh && activeCurve) {
        const t = (elapsed * 0.42) % 1;
        travelerMesh.position.copy(activeCurve.getPointAt(t));
      }

      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 800;
      const h = container.clientHeight || 600;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(handleResize);
    ro.observe(container);
    window.addEventListener('resize', handleResize);

    return () => {
      disposed = true;
      cancelAnimationFrame(animId);
      ro.disconnect();
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      controls.dispose();
      renderer.dispose();
    };
  }, [originSpec, biopsySpec]);

  const handleResetView = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(0.45, 0.18, 1.85);
      controlsRef.current.target.set(0, 0.06, 0);
      controlsRef.current.update();
    }
  };

  const toggleSystem = (key: SystemKey) => {
    setVisibleSystems((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="space-y-2">
      <section className="px-4 py-6 sm:px-8 sm:py-8 space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              01
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
              3D Organ Mapper
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-zinc-400">
              Real Z-Anatomy 3D human organs mapping the likely tumor origin, biopsy site, and metastatic path.
            </p>
          </div>

          <div className="flex flex-wrap items-center divide-x divide-white/[0.12]">
            <div className="pr-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Origin
              </div>
              <div className="mt-1 text-sm font-semibold text-emerald-400">
                {originSpec ? originSpec.label.split(' ')[0] : 'Pending'}
              </div>
            </div>
            <div className="px-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Biopsy
              </div>
              <div className="mt-1 text-sm font-semibold text-amber-400">
                {biopsySpec.label.split(' ')[0]}
              </div>
            </div>
            <div className="pl-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Status
              </div>
              <div className="mt-1 font-mono-tech text-xs font-semibold text-zinc-200 tabular-nums">
                {loadedCount < SYSTEM_FILES.length
                  ? `${loadedCount}/${SYSTEM_FILES.length} loaded`
                  : 'Ready'}
              </div>
            </div>
          </div>
        </div>

        {/* Full-bleed dark 3D viewport */}
        <div
          ref={viewerWrapRef}
          className={`relative w-full overflow-hidden border border-white/[0.08] bg-[#040406] ${
            isFullscreen
              ? 'h-screen w-screen rounded-none border-0'
              : 'h-[calc(100svh-245px)] min-h-[380px] max-h-[600px] rounded-xl'
          }`}
        >
          <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

          {/* Audience title overlay in Fullscreen */}
          {isFullscreen && (
            <div className="pointer-events-none absolute top-6 left-8 flex items-center gap-3">
              <span className="rounded-md border border-emerald-400/40 bg-emerald-400/10 px-2.5 py-1 font-mono-tech text-xs font-semibold uppercase tracking-[0.14em] text-emerald-300">
                3D Anatomy
              </span>
              <span className="text-lg font-semibold tracking-tight text-white">
                {originSpec ? `${originSpec.label} → ${biopsySpec.label}` : biopsySpec.label}
              </span>
            </div>
          )}

          {/* Hovered anatomical structure indicator */}
          {hoveredPart && (
            <div className="pointer-events-none absolute right-4 top-4 z-10 flex items-center gap-2 rounded-md border border-white/[0.14] bg-black/85 px-3 py-1.5 font-mono-tech text-xs text-zinc-200 backdrop-blur-md">
              <Crosshair className="h-3.5 w-3.5 text-emerald-400" />
              <span>{hoveredPart}</span>
            </div>
          )}

          {/* Layer & camera controls floating bottom */}
          <div className={`pointer-events-none absolute left-4 right-4 z-10 flex flex-wrap items-center justify-between gap-2 ${isFullscreen ? 'bottom-6 left-8 right-8' : 'bottom-4'}`}>
            <div className="pointer-events-auto flex flex-wrap items-center gap-1 rounded-md border border-white/[0.12] bg-black/75 p-1 backdrop-blur-md">
              {SYSTEM_FILES.map(({ key, label }) => {
                const active = visibleSystems[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => toggleSystem(key)}
                    className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-[0.1em] transition-colors cursor-pointer ${
                      active
                        ? 'bg-white/[0.16] font-semibold text-white'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {active ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="pointer-events-auto flex items-center gap-2">
              <button
                type="button"
                onClick={() => setAutoRotate((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.12] bg-black/75 px-3 py-1.5 font-mono-tech text-[10px] uppercase tracking-[0.1em] text-zinc-300 backdrop-blur-md hover:border-white/[0.28] hover:text-white cursor-pointer"
              >
                {autoRotate ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                {autoRotate ? 'Pause' : 'Spin'}
              </button>
              <button
                type="button"
                onClick={handleResetView}
                className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.12] bg-black/75 px-3 py-1.5 font-mono-tech text-[10px] uppercase tracking-[0.1em] text-zinc-300 backdrop-blur-md hover:border-white/[0.28] hover:text-white cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                Reset
              </button>
              <button
                type="button"
                onClick={toggleFullscreen}
                className="inline-flex items-center gap-1.5 rounded-md bg-emerald-400 px-3.5 py-1.5 font-mono-tech text-[10px] font-bold uppercase tracking-[0.1em] text-black shadow-[0_0_18px_rgba(52,211,153,0.35)] transition-all hover:bg-emerald-300 cursor-pointer"
              >
                {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                {isFullscreen ? 'Exit' : 'Fullscreen'}
              </button>
            </div>
          </div>
        </div>

        {/* Clean 3-column summary strip below canvas */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-3.5 text-xs">
          <div className="flex flex-wrap items-center gap-6 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              Predicted Origin · <span className="text-white">{originSpec ? originSpec.label : 'Pending'}</span>
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              Biopsy Site · <span className="text-white">{biopsySpec.label}</span>
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-0.5 w-4 rounded-full bg-white" />
              Tropism Route ·{' '}
              <span className="text-white">
                {originSpec ? `${originSpec.label.split(' ')[0]} → ${biopsySpec.label.split(' ')[0]}` : 'Pending'}
              </span>
            </span>
          </div>

          <span className="text-zinc-500">
            Drag to orbit · Scroll to zoom · Double-click organ to focus
          </span>
        </div>
      </section>
    </div>
  );
}
