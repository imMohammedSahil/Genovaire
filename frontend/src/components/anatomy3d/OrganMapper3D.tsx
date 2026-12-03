import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { Info, MapPin } from 'lucide-react';

interface Props {
  predictedOrigin: string | null;
  observedSite: string;
}

interface OrganAnchor {
  label: string;
  position: [number, number, number];
}

const ORGAN_COORDS: Record<string, OrganAnchor> = {
  Brain: { label: 'Brain / CNS', position: [0, 1.55, 0.05] },
  GBM: { label: 'Brain (GBM)', position: [0, 1.55, 0.05] },
  LGG: { label: 'Brain (LGG)', position: [0, 1.55, 0.05] },
  HNSC: { label: 'Head & Neck', position: [0, 1.18, 0.08] },
  THCA: { label: 'Thyroid', position: [0, 1.05, 0.12] },
  LUAD: { label: 'Lung (LUAD)', position: [-0.32, 0.62, 0.1] },
  LUSC: { label: 'Lung (LUSC)', position: [0.32, 0.62, 0.1] },
  BRCA: { label: 'Breast', position: [-0.28, 0.54, 0.28] },
  ESCA: { label: 'Esophagus', position: [0, 0.56, 0.02] },
  STAD: { label: 'Stomach', position: [0.16, 0.25, 0.15] },
  LIHC: { label: 'Liver (LIHC)', position: [-0.26, 0.24, 0.16] },
  Liver: { label: 'Liver Biopsy', position: [-0.26, 0.24, 0.16] },
  PAAD: { label: 'Pancreas', position: [0.04, 0.14, 0.06] },
  COAD: { label: 'Colon (COAD)', position: [-0.18, -0.14, 0.18] },
  READ: { label: 'Rectum (READ)', position: [0, -0.34, 0.12] },
  KIRC: { label: 'Kidney (KIRC)', position: [-0.24, 0.06, -0.14] },
  KIRP: { label: 'Kidney (KIRP)', position: [0.24, 0.06, -0.14] },
  BLCA: { label: 'Bladder', position: [0, -0.44, 0.16] },
  PRAD: { label: 'Prostate', position: [0, -0.54, 0.14] },
  OV: { label: 'Ovary', position: [0.22, -0.44, 0.1] },
  UCEC: { label: 'Uterus', position: [0, -0.42, 0.08] },
  SKCM: { label: 'Skin / Melanoma', position: [0.58, 0.42, 0.06] },
  LymphNode: { label: 'Lymph Node', position: [0.22, 0.92, 0.14] },
  Lung: { label: 'Lung Biopsy', position: [0.32, 0.62, 0.1] },
};

function resolveCoord(key: string): OrganAnchor {
  if (ORGAN_COORDS[key]) return ORGAN_COORDS[key];
  const upper = key.toUpperCase();
  for (const [k, v] of Object.entries(ORGAN_COORDS)) {
    if (upper.includes(k.toUpperCase())) return v;
  }
  return { label: key || 'Unknown Site', position: [0.35, 0.1, 0.2] };
}

export function OrganMapper3D({ predictedOrigin, observedSite }: Props) {
  const mountRef = useRef<HTMLDivElement | null>(null);

  const originAnchor = predictedOrigin ? resolveCoord(predictedOrigin) : null;
  const biopsyAnchor = resolveCoord(observedSite || 'Liver');

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 400;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x020617);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0, 0.45, 4.1);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const ambient = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(ambient);
    const dirLight = new THREE.DirectionalLight(0x93c5fd, 1.1);
    dirLight.position.set(2, 4, 3);
    scene.add(dirLight);

    const bodyGroup = new THREE.Group();
    scene.add(bodyGroup);

    const wireMat = new THREE.MeshStandardMaterial({
      color: 0x334155,
      transparent: true,
      opacity: 0.28,
      wireframe: true,
    });

    // Stylized anatomical silhouette (head, torso, pelvis)
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.28, 18, 14), wireMat);
    head.position.set(0, 1.55, 0);
    bodyGroup.add(head);

    const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.36, 1.35, 20, 6), wireMat);
    torso.position.set(0, 0.45, 0);
    bodyGroup.add(torso);

    const pelvis = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.26, 0.55, 18, 3), wireMat);
    pelvis.position.set(0, -0.45, 0);
    bodyGroup.add(pelvis);

    // Observed biopsy marker (amber)
    const biopsyMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.09, 20, 20),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0xd97706, emissiveIntensity: 0.7 })
    );
    biopsyMesh.position.set(...biopsyAnchor.position);
    bodyGroup.add(biopsyMesh);

    // Predicted primary origin marker (emerald) + illustrative tropism arc
    if (originAnchor) {
      const originMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 24, 24),
        new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x059669, emissiveIntensity: 0.85 })
      );
      originMesh.position.set(...originAnchor.position);
      bodyGroup.add(originMesh);

      const start = new THREE.Vector3(...originAnchor.position);
      const end = new THREE.Vector3(...biopsyAnchor.position);
      const mid = start.clone().add(end).multiplyScalar(0.5);
      mid.z += 0.45;

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 28, 0.018, 8, false),
        new THREE.MeshStandardMaterial({
          color: 0x38bdf8,
          emissive: 0x0284c7,
          emissiveIntensity: 0.6,
          transparent: true,
          opacity: 0.85,
        })
      );
      bodyGroup.add(tube);
    }

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      bodyGroup.rotation.y += 0.0045;
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 400;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', handleResize);
      renderer.dispose();
    };
  }, [originAnchor, biopsyAnchor]);

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2 px-3.5 py-2 rounded-lg border border-sky-500/35 bg-sky-500/10 text-sky-200 text-xs">
        <Info className="w-4 h-4 shrink-0 text-sky-400" />
        <span>
          <strong>Illustrative Anatomical Visualization:</strong> The 3D organ coordinates and metastatic
          tropism arc are an illustrative clinical summary connecting the predicted primary site to the
          observed biopsy site (not a spatial CT/MRI reconstruction).
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div ref={mountRef} className="w-full h-[380px] rounded-lg overflow-hidden" />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
          <div className="flex items-center gap-2">
            <MapPin className="w-4 h-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">Spatial Mapping Legend</h3>
          </div>

          <div className="space-y-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
              <div className="flex items-center gap-2 text-emerald-300 font-semibold mb-1">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block" />
                Predicted Primary Origin
              </div>
              <div className="text-slate-200 font-mono">
                {predictedOrigin ? `${predictedOrigin} (${originAnchor?.label})` : 'Run prediction first'}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
              <div className="flex items-center gap-2 text-amber-300 font-semibold mb-1">
                <span className="w-2.5 h-2.5 rounded-full bg-amber-500 inline-block" />
                Observed Biopsy Site
              </div>
              <div className="text-slate-200 font-mono">{biopsyAnchor.label}</div>
            </div>

            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
              <div className="flex items-center gap-2 text-sky-300 font-semibold mb-1">
                <span className="w-4 h-0.5 bg-sky-400 inline-block" />
                Illustrative Tropism Route
              </div>
              <p className="text-slate-400">
                Directional hypothesis arc from predicted primary tissue to sampled metastasis.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
