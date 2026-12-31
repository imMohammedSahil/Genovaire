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
    meshKeywords: ['lung', 'lobe of right lung', 'lobe of left lung'],
    fallbackPos: [-0.14, 0.34, 0.04],
  },
  LUSC: {
    label: 'Lung (LUSC)',
    system: 'respiratory',
    meshKeywords: ['lung', 'lobe of left lung', 'lobe of right lung'],
    fallbackPos: [0.14, 0.34, 0.04],
  },
  Lung: {
    label: 'Lung',
    system: 'respiratory',
    meshKeywords: ['lung', 'lobe of right lung', 'lobe of left lung'],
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

function createHaloTexture(hex: string): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.22, hex);
  grad.addColorStop(0.55, `${hex}44`);
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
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
  const [selectedView, setSelectedView] = useState<'overview' | 'origin' | 'biopsy'>('overview');

  useEffect(() => {
    const onFsChange = () => {
      const fs = document.fullscreenElement === viewerWrapRef.current;
      setIsFullscreen(fs);
      // Re-frame camera cleanly after fullscreen layout settles
      setTimeout(() => {
        focusViewRef.current?.('overview');
      }, 60);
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
  const focusViewRef = useRef<((mode: 'overview' | 'origin' | 'biopsy' | 'reset') => void) | null>(null);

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
    camera.position.set(0.28, 0.24, 1.25);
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

    // Smooth camera transition state (lerps both camera position & OrbitControls target)
    let transitionActive = false;
    let resetRotationActive = false;
    const goalCamPos = new THREE.Vector3();
    const goalTarget = new THREE.Vector3();
    let isDragging = false;
    let hasUserInteracted = false;

    const startTransition = (targetPos: THREE.Vector3, camPos: THREE.Vector3, resetRot = false) => {
      goalTarget.copy(targetPos);
      goalCamPos.copy(camPos);
      resetRotationActive = resetRot;
      transitionActive = true;
    };

    const onControlStart = () => {
      isDragging = true;
      hasUserInteracted = true;
      transitionActive = false;
      resetRotationActive = false;
    };
    const onControlEnd = () => {
      isDragging = false;
    };
    controls.addEventListener('start', onControlStart);
    controls.addEventListener('end', onControlEnd);

    // Dramatic 3-point + dual-rim studio lighting so organs show real 3D curvature & shadows
    scene.add(new THREE.AmbientLight(0xffffff, 0.32));
    scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x090d16, 0.55));
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.5);
    keyLight.position.set(2.8, 3.8, 3.2);
    scene.add(keyLight);

    const frontFill = new THREE.DirectionalLight(0xcbd5e1, 0.55);
    frontFill.position.set(-1.5, 0.4, 2.8);
    scene.add(frontFill);

    const rimLight = new THREE.DirectionalLight(0x94a3b8, 1.8);
    rimLight.position.set(-2.6, 1.8, -2.6);
    scene.add(rimLight);

    const bottomFill = new THREE.DirectionalLight(0x34d399, 0.65);
    bottomFill.position.set(0, -2.8, 1.4);
    scene.add(bottomFill);

    // Subtle floor polar calibration ring for spatial grounding
    const gridRing = new THREE.PolarGridHelper(0.72, 12, 5, 64, 0x27272a, 0x18181b);
    gridRing.position.set(0, -0.92, 0);
    scene.add(gridRing);

    const anatomyRoot = new THREE.Group();
    scene.add(anatomyRoot);

    const overlayGroup = new THREE.Group();
    anatomyRoot.add(overlayGroup);

    // Z-Anatomy models are ~1.7m tall in Y-up meters; center around Y=0.88
    const normalizedCenter = new THREE.Vector3(0, -0.88, 0);

    // Delicate x-ray glass skeleton so ribs frame organs without obscuring them
    const skeletalBaseMat = new THREE.MeshPhysicalMaterial({
      color: 0xa1a1aa,
      emissive: 0x09090b,
      emissiveIntensity: 0.14,
      transparent: true,
      opacity: 0.18,
      roughness: 0.52,
      metalness: 0.1,
      depthWrite: false,
    });

    // Smoked obsidian-glass surrounding organs
    const organGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0x334155,
      emissive: 0x020617,
      emissiveIntensity: 0.16,
      transparent: true,
      opacity: 0.28,
      roughness: 0.22,
      metalness: 0.18,
      clearcoat: 0.85,
      clearcoatRoughness: 0.18,
      depthWrite: false,
    });

    // Crisp bright teal material so fine lymphatic nodes & organs read clearly next to skeleton
    const lymphaticMat = new THREE.MeshPhysicalMaterial({
      color: 0x5eead4,
      emissive: 0x14b8a6,
      emissiveIntensity: 0.62,
      transparent: true,
      opacity: 0.9,
      roughness: 0.22,
      metalness: 0.08,
      clearcoat: 0.72,
      clearcoatRoughness: 0.2,
      depthWrite: true,
    });

    // Sculpted bioluminescent emerald for predicted primary organ (rich shading, not flat plastic)
    const originMat = new THREE.MeshPhysicalMaterial({
      color: 0x10b981,
      emissive: 0x047857,
      emissiveIntensity: 0.36,
      roughness: 0.22,
      metalness: 0.06,
      clearcoat: 0.78,
      clearcoatRoughness: 0.16,
      transparent: true,
      opacity: 0.82,
    });

    // Sculpted warm copper-amber for observed biopsy organ
    const biopsyMat = new THREE.MeshPhysicalMaterial({
      color: 0xd97706,
      emissive: 0x78350f,
      emissiveIntensity: 0.26,
      roughness: 0.26,
      metalness: 0.08,
      clearcoat: 0.72,
      clearcoatRoughness: 0.2,
      transparent: true,
      opacity: 0.86,
    });

    const emeraldHaloTex = createHaloTexture('#34d399');
    const amberHaloTex = createHaloTexture('#fbbf24');
    const originPoints: THREE.Vector3[] = [];
    const biopsyPoints: THREE.Vector3[] = [];
    const originBox = new THREE.Box3();
    const biopsyBox = new THREE.Box3();
    const interactiveMeshes: { mesh: THREE.Mesh; system: SystemKey }[] = [];
    let travelerMesh: THREE.Group | null = null;
    let originPulseRing: THREE.Mesh | null = null;
    let biopsyPulseRing: THREE.Mesh | null = null;
    let activeCurve: THREE.QuadraticBezierCurve3 | null = null;
    let originLocalAnchor = new THREE.Vector3(...(originSpec?.fallbackPos ?? [0, 0.3, 0]));
    let biopsyLocalAnchor = new THREE.Vector3(...biopsySpec.fallbackPos);

    const frameBox = (
      localBox: THREE.Box3,
      fallbackLocal: THREE.Vector3,
      minDist = 0.36,
      padding = 1.12,
      resetRot = false
    ) => {
      const hasBox = !localBox.isEmpty();
      const localCenter = hasBox ? localBox.getCenter(new THREE.Vector3()) : fallbackLocal.clone();
      const worldCenter = resetRot
        ? localCenter.clone()
        : anatomyRoot.localToWorld(localCenter.clone());
      const sphere = hasBox
        ? localBox.getBoundingSphere(new THREE.Sphere())
        : new THREE.Sphere(fallbackLocal.clone(), 0.14);
      const vFov = THREE.MathUtils.degToRad(camera.fov);
      const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(0.8, camera.aspect));
      const limitingFov = Math.min(vFov, hFov);
      const fitDist = (sphere.radius / Math.sin(limitingFov / 2)) * padding;
      const dist = Math.max(minDist, Math.min(2.0, fitDist));
      const dir = resetRot
        ? new THREE.Vector3(0, 0.08, 1.0).normalize()
        : new THREE.Vector3(0.18, 0.1, 1.0).normalize();
      const camPos = worldCenter.clone().addScaledVector(dir, dist);
      startTransition(worldCenter, camPos, resetRot);
    };

    const getSitesBox = () => {
      const combined = new THREE.Box3();
      if (!originBox.isEmpty()) combined.union(originBox);
      if (!biopsyBox.isEmpty()) combined.union(biopsyBox);
      return combined;
    };

    const focusView = (mode: 'overview' | 'origin' | 'biopsy' | 'reset') => {
      if (mode === 'reset') {
        setSelectedView('overview');
        const combined = getSitesBox();
        if (!combined.isEmpty()) {
          combined.expandByScalar(0.06);
          frameBox(combined, new THREE.Vector3(0, 0.16, 0), 0.72, 1.18, true);
        } else {
          startTransition(new THREE.Vector3(0, 0.16, 0), new THREE.Vector3(0, 0.24, 1.18), true);
        }
        return;
      }
      setSelectedView(mode);
      if (mode === 'origin' && originSpec) {
        setAutoRotate(false);
        frameBox(originBox, originLocalAnchor, 0.36, 1.08);
        return;
      }
      if (mode === 'biopsy') {
        setAutoRotate(false);
        frameBox(biopsyBox, biopsyLocalAnchor, 0.34, 1.08);
        return;
      }
      // Overview: tightly frame origin + biopsy + connecting arc
      const combined = getSitesBox();
      if (!combined.isEmpty()) {
        combined.expandByScalar(0.06);
        frameBox(combined, new THREE.Vector3(0, 0.16, 0), 0.72, 1.18);
      } else {
        startTransition(new THREE.Vector3(0, 0.16, 0), new THREE.Vector3(0.26, 0.24, 1.18), true);
      }
    };
    focusViewRef.current = focusView;

    const makePulseRing = (color: number) => {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.032, 0.04, 48),
        new THREE.MeshBasicMaterial({
          color,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.75,
          depthTest: false,
        })
      );
      ring.renderOrder = 6;
      return ring;
    };

    const rebuildOverlay = () => {
      overlayGroup.clear();
      travelerMesh = null;
      originPulseRing = null;
      biopsyPulseRing = null;
      activeCurve = null;

      if (originPoints.length > 0) {
        const avg = new THREE.Vector3();
        originPoints.forEach((p) => avg.add(p));
        avg.divideScalar(originPoints.length);
        originLocalAnchor = avg;
      } else if (originSpec) {
        originLocalAnchor = new THREE.Vector3(...originSpec.fallbackPos);
      }

      if (biopsyPoints.length > 0) {
        const avg = new THREE.Vector3();
        biopsyPoints.forEach((p) => avg.add(p));
        avg.divideScalar(biopsyPoints.length);
        biopsyLocalAnchor = avg;
      } else {
        biopsyLocalAnchor = new THREE.Vector3(...biopsySpec.fallbackPos);
      }

      // Biopsy core beacon + soft halo + pulsing ring
      const biopsyCore = new THREE.Mesh(
        new THREE.SphereGeometry(0.014, 20, 20),
        new THREE.MeshBasicMaterial({ color: 0xfde68a, depthTest: false })
      );
      biopsyCore.position.copy(biopsyLocalAnchor);
      biopsyCore.renderOrder = 7;
      overlayGroup.add(biopsyCore);

      const biopsyHalo = new THREE.Sprite(
        new THREE.SpriteMaterial({
          map: amberHaloTex,
          transparent: true,
          opacity: 0.85,
          depthWrite: false,
          depthTest: false,
        })
      );
      biopsyHalo.scale.set(0.14, 0.14, 1);
      biopsyHalo.position.copy(biopsyLocalAnchor);
      biopsyHalo.renderOrder = 6;
      overlayGroup.add(biopsyHalo);

      biopsyPulseRing = makePulseRing(0xfbbf24);
      biopsyPulseRing.position.copy(biopsyLocalAnchor);
      overlayGroup.add(biopsyPulseRing);

      if (originSpec) {
        // Origin core beacon + soft halo + pulsing ring
        const originCore = new THREE.Mesh(
          new THREE.SphereGeometry(0.016, 20, 20),
          new THREE.MeshBasicMaterial({ color: 0xa7f3d0, depthTest: false })
        );
        originCore.position.copy(originLocalAnchor);
        originCore.renderOrder = 7;
        overlayGroup.add(originCore);

        const originHalo = new THREE.Sprite(
          new THREE.SpriteMaterial({
            map: emeraldHaloTex,
            transparent: true,
            opacity: 0.9,
            depthWrite: false,
            depthTest: false,
          })
        );
        originHalo.scale.set(0.16, 0.16, 1);
        originHalo.position.copy(originLocalAnchor);
        originHalo.renderOrder = 6;
        overlayGroup.add(originHalo);

        originPulseRing = makePulseRing(0x34d399);
        originPulseRing.position.copy(originLocalAnchor);
        overlayGroup.add(originPulseRing);

        // Metastatic tropism arc connecting Origin -> Biopsy
        const mid = originLocalAnchor.clone().add(biopsyLocalAnchor).multiplyScalar(0.5);
        const dist = originLocalAnchor.distanceTo(biopsyLocalAnchor);
        mid.z += Math.max(0.2, dist * 0.46);

        const curve = new THREE.QuadraticBezierCurve3(originLocalAnchor, mid, biopsyLocalAnchor);
        activeCurve = curve;

        // Outer soft glowing sheath
        const outerTube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 56, 0.012, 8, false),
          new THREE.MeshBasicMaterial({
            color: 0x34d399,
            transparent: true,
            opacity: 0.16,
            depthWrite: false,
          })
        );
        overlayGroup.add(outerTube);

        // Crisp inner signal arc
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 56, 0.0042, 8, false),
          new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.88,
          })
        );
        overlayGroup.add(tube);

        // Traveling luminous pulse group
        const grp = new THREE.Group();
        grp.add(
          new THREE.Mesh(
            new THREE.SphereGeometry(0.009, 14, 14),
            new THREE.MeshBasicMaterial({ color: 0xffffff })
          )
        );
        const tHalo = new THREE.Sprite(
          new THREE.SpriteMaterial({
            map: emeraldHaloTex,
            transparent: true,
            opacity: 0.95,
            depthWrite: false,
          })
        );
        tHalo.scale.set(0.085, 0.085, 1);
        grp.add(tHalo);
        travelerMesh = grp;
        overlayGroup.add(grp);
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
              const center = box.getCenter(new THREE.Vector3());
              const localCenter = anatomyRoot.worldToLocal(center.clone());
              originPoints.push(localCenter);
              const localMin = anatomyRoot.worldToLocal(box.min.clone());
              const localMax = anatomyRoot.worldToLocal(box.max.clone());
              originBox.expandByPoint(localMin);
              originBox.expandByPoint(localMax);
            } else if (isBiopsy) {
              obj.material = biopsyMat;
              obj.renderOrder = 2;
              const box = new THREE.Box3().setFromObject(obj);
              const center = box.getCenter(new THREE.Vector3());
              const localCenter = anatomyRoot.worldToLocal(center.clone());
              biopsyPoints.push(localCenter);
              const localMin = anatomyRoot.worldToLocal(box.min.clone());
              const localMax = anatomyRoot.worldToLocal(box.max.clone());
              biopsyBox.expandByPoint(localMin);
              biopsyBox.expandByPoint(localMax);
            } else if (key === 'lymphatic') {
              obj.material = lymphaticMat;
              obj.renderOrder = 3;
              // Gently enlarge tiny lymph nodes around their own center so they read clearly
              // without scaling up larger organs (spleen, thymus).
              const lowerName = name.toLowerCase();
              const isMajorLymphOrgan =
                lowerName.includes('spleen') || lowerName.includes('thymus');
              if (!isMajorLymphOrgan && obj.geometry) {
                const g = obj.geometry.clone();
                g.computeBoundingBox();
                if (g.boundingBox) {
                  const sphere = g.boundingBox.getBoundingSphere(new THREE.Sphere());
                  if (sphere.radius > 0 && sphere.radius < 0.025) {
                    const c = g.boundingBox.getCenter(new THREE.Vector3());
                    g.translate(-c.x, -c.y, -c.z);
                    g.scale(1.6, 1.6, 1.6);
                    g.translate(c.x, c.y, c.z);
                    obj.geometry = g;
                  } else {
                    g.dispose();
                  }
                } else {
                  g.dispose();
                }
              }
            } else {
              obj.material = key === 'skeletal' ? skeletalBaseMat : organGlassMat;
            }

            if (key !== 'skeletal') {
              interactiveMeshes.push({ mesh: obj, system: key });
            }
          });

          anatomyRoot.add(sysGroup);
          systemGroupsRef.current[key] = sysGroup;
          doneCount += 1;
          setLoadedCount(doneCount);
          rebuildOverlay();
          if (doneCount === SYSTEM_FILES.length && !hasUserInteracted) {
            focusView('overview');
          }
        },
        undefined,
        () => {
          if (disposed) return;
          doneCount += 1;
          setLoadedCount(doneCount);
        }
      );
    });

    // Raycaster for hover inspection & smooth double-click organ framing
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const getVisibleMeshes = () =>
      interactiveMeshes
        .filter(({ system }) => systemGroupsRef.current[system]?.visible !== false)
        .map(({ mesh }) => mesh);

    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(getVisibleMeshes(), false);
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
      const hits = raycaster.intersectObjects(getVisibleMeshes(), false);
      if (hits.length > 0) {
        const hitObj = hits[0].object as THREE.Mesh;
        const box = new THREE.Box3().setFromObject(hitObj);
        const worldCenter = box.getCenter(new THREE.Vector3());
        const sphere = box.getBoundingSphere(new THREE.Sphere());
        const fovRad = THREE.MathUtils.degToRad(camera.fov);
        const fitDist = (sphere.radius / Math.sin(fovRad / 2)) * 1.6;
        const dist = Math.max(0.38, Math.min(1.6, fitDist));
        const viewDir = camera.position.clone().sub(controls.target).normalize();
        const camPos = worldCenter.clone().addScaledVector(viewDir, dist);
        setAutoRotate(false);
        startTransition(worldCenter, camPos);
      } else {
        focusView('overview');
      }
    };
    renderer.domElement.addEventListener('dblclick', onDoubleClick);

    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      if (autoRotateRef.current && !isDragging && !transitionActive) {
        anatomyRoot.rotation.y += 0.0028;
      }

      if (transitionActive) {
        controls.target.lerp(goalTarget, 0.14);
        camera.position.lerp(goalCamPos, 0.14);

        let rotDone = true;
        if (resetRotationActive) {
          // Shortest angular delta back to 0 (front-facing)
          let delta = -anatomyRoot.rotation.y;
          delta = ((delta + Math.PI) % (Math.PI * 2)) - Math.PI;
          if (Math.abs(delta) < 0.005) {
            anatomyRoot.rotation.y = 0;
          } else {
            anatomyRoot.rotation.y += delta * 0.14;
            rotDone = false;
          }
        }

        if (
          rotDone &&
          controls.target.distanceTo(goalTarget) < 0.004 &&
          camera.position.distanceTo(goalCamPos) < 0.004
        ) {
          controls.target.copy(goalTarget);
          camera.position.copy(goalCamPos);
          transitionActive = false;
          resetRotationActive = false;
        }
      }

      if (travelerMesh && activeCurve) {
        const t = (elapsed * 0.45) % 1;
        travelerMesh.position.copy(activeCurve.getPointAt(t));
      }

      // Animate pulsing radar rings facing the camera
      const p1 = (elapsed * 0.7) % 1;
      const p2 = (elapsed * 0.7 + 0.5) % 1;
      if (originPulseRing) {
        originPulseRing.lookAt(camera.position);
        const s = 0.7 + p1 * 1.9;
        originPulseRing.scale.set(s, s, 1);
        (originPulseRing.material as THREE.MeshBasicMaterial).opacity = (1 - p1) * 0.72;
      }
      if (biopsyPulseRing) {
        biopsyPulseRing.lookAt(camera.position);
        const s = 0.7 + p2 * 1.8;
        biopsyPulseRing.scale.set(s, s, 1);
        (biopsyPulseRing.material as THREE.MeshBasicMaterial).opacity = (1 - p2) * 0.68;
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
      controls.removeEventListener('start', onControlStart);
      controls.removeEventListener('end', onControlEnd);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      emeraldHaloTex.dispose();
      amberHaloTex.dispose();
      focusViewRef.current = null;
      controls.dispose();
      renderer.dispose();
    };
  }, [originSpec, biopsySpec]);

  const handleResetView = () => {
    focusViewRef.current?.('reset');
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
              <div className="mt-1 text-sm font-semibold text-zinc-200 tabular-nums">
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

        {/* Clean 3-column summary strip below canvas (click to focus camera) */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-3.5 text-xs">
          <div className="flex flex-wrap items-center gap-3 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
            <button
              type="button"
              onClick={() => focusViewRef.current?.('origin')}
              disabled={!originSpec}
              className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 transition-colors cursor-pointer disabled:cursor-default disabled:opacity-50 ${
                selectedView === 'origin'
                  ? 'border-emerald-400/50 bg-emerald-400/10 text-emerald-300'
                  : 'border-white/[0.08] hover:border-white/[0.2] hover:text-white'
              }`}
            >
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              Predicted Origin · <span className="text-white">{originSpec ? originSpec.label : 'Pending'}</span>
            </button>
            <button
              type="button"
              onClick={() => focusViewRef.current?.('biopsy')}
              className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 transition-colors cursor-pointer ${
                selectedView === 'biopsy'
                  ? 'border-amber-400/50 bg-amber-400/10 text-amber-300'
                  : 'border-white/[0.08] hover:border-white/[0.2] hover:text-white'
              }`}
            >
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              Biopsy Site · <span className="text-white">{biopsySpec.label}</span>
            </button>
            <button
              type="button"
              onClick={() => focusViewRef.current?.('overview')}
              className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 transition-colors cursor-pointer ${
                selectedView === 'overview'
                  ? 'border-white/[0.28] bg-white/[0.08] text-white'
                  : 'border-white/[0.08] hover:border-white/[0.2] hover:text-white'
              }`}
            >
              <span className="h-0.5 w-4 rounded-full bg-white" />
              Tropism Route ·{' '}
              <span className="text-white">
                {originSpec ? `${originSpec.label.split(' ')[0]} → ${biopsySpec.label.split(' ')[0]}` : 'Pending'}
              </span>
            </button>
          </div>

          <span className="text-zinc-500">
            Click badges or double-click an organ to focus · Drag to orbit
          </span>
        </div>
      </section>
    </div>
  );
}
