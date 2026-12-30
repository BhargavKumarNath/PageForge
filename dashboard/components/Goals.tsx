import { goals } from "@/lib/data";
import Icon from "./Icon";

const verdicts = { met: "Met", failed: "Failed", dropped: "Not built" };

export default function Goals() {
  return (
    <div className="goals">
      {goals.map(g => (
        <details key={g.goal} className={g.verdict}>
          <summary>
            <span className="verdict"><Icon name={g.verdict} />{verdicts[g.verdict]}</span>
            <span className="goal">{g.goal}</span>
            <span className="target">Goal: {g.target}</span>
            <span className="outcome">{g.result}</span>
          </summary>
          <p>{g.why}</p>
        </details>
      ))}
    </div>
  );
}
