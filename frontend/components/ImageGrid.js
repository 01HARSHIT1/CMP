export default function ImageGrid({ title, images }) {
  if (!images || images.length === 0) return null;

  return (
    <div className="section">
      <h3>{title}</h3>
      <div className="grid">
        {images.map((src) => (
          <img key={src} src={src} alt="generated panel" className="image-card" />
        ))}
      </div>
    </div>
  );
}
