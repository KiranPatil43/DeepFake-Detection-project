import Stage from "./Stage";
import Story from "./Story";

export const PRODUCT_NAME = "Trace";

/** Phase 16: cinematic chapter journey (reference translation) followed by
 *  the full preserved Story — challenge, method, models, research, FAQ. */
export default function Landing() {
  return (
    <div className="landing overflow-x-clip antialiased">
      <Stage />
      <div className="p16-story">
        <Story />
      </div>
    </div>
  );
}
