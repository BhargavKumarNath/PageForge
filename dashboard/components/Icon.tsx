const paths = {
  play: "M6 4l10 6-10 6z",
  pause: "M5 4h3.5v12H5zM11.5 4H15v12h-3.5z",
  again: "M10 4a6 6 0 1 1-5.7 4.1l1.7.6A4.2 4.2 0 1 0 10 5.8V8.500L5.500 5 10 1.500z",
  met: "M4 10.600l1.600-1.700 2.900 2.900 6-6.800 1.700 1.500-7.600 8.600z",
  failed: "M5.600 4.200L10 8.600l4.400-4.400 1.400 1.400L11.400 10l4.400 4.400-1.400 1.400L10 11.400l-4.400 4.400-1.400-1.400L8.600 10 4.200 5.600z",
  dropped: "M4 8.900h12v2.200H4z",
  theme: "M10 2.500a7.500 7.500 0 1 0 0 15zM10 1a9 9 0 1 1 0 18 9 9 0 0 1 0-18z",
};

export default function Icon({ name }: { name: keyof typeof paths }) {
  return (
    <svg className="icon" viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
      <path d={paths[name]} fill="currentColor" />
    </svg>
  );
}
