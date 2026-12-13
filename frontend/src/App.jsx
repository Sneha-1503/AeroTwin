
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import "./App.css";

function TurbineBlade() {
  return (
    <group>
      {/* Blade body */}
      <mesh position={[0, 0.3, 0]} rotation={[0, 0, -0.15]}>
        <boxGeometry args={[0.7, 2.5, 0.25]} />
        <meshStandardMaterial
          color="#b8c2cc"
          metalness={0.8}
          roughness={0.3}
        />
      </mesh>

      {/* Blade base */}
      <mesh position={[0, -1.1, 0]}>
        <boxGeometry args={[1.2, 0.5, 0.6]} />
        <meshStandardMaterial
          color="#667788"
          metalness={0.7}
          roughness={0.4}
        />
      </mesh>
    </group>
  );
}

function App() {
  return (
    <div className="app">
      <h1>AeroTwin</h1>
      <p>Physics-Informed Digital Twin</p>

      <div className="viewer">
        <Canvas camera={{ position: [3, 2, 5], fov: 45 }}>
          <ambientLight intensity={1.5} />
          <directionalLight position={[5, 5, 5]} intensity={3} />

          <TurbineBlade />
          <OrbitControls />
        </Canvas>
      </div>

      <p>Drag to rotate | Scroll to zoom</p>
    </div>
  );
}

export default App;
