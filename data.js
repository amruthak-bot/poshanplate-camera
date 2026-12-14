// Dish bank + nutrition targets lifted unchanged from this app's own Poshan Score engine
// (main.js: nt, Dr, zu()). Nutrition per plate is modelled from IFCT 2017, not measured.
export const TARGETS = {
  mixed: { label: 'Mixed hostel', protein: 16.6, iron: 8, fibre: 10 },
  men:   { label: 'Men',          protein: 18,   iron: 6.3, fibre: 10 },
  women: { label: 'Women',        protein: 15.2, iron: 9.7, fibre: 10 },
};
export const WEIGHTS = {
  equal: { label: 'Equal', w: [1/3, 1/3, 1/3] },
  iron:  { label: 'Iron priority', w: [0.3, 0.45, 0.25] },
};
// Band widths per recipe tag, as in the app (A audited, B recipe-based, C modelled).
export const BAND = { A: 0.05, B: 0.15, C: 0.25 };

export const DISHES = [
  { id: 'dosa', name: "Plain dosa + chutney", meal: 'breakfast', cat: 'dosa', protein: 4.5, iron: 1.2, fibre: 1.5, cost: 35, complement: true, tag: 'C' },
  { id: 'puri', name: "Puri + aloo bhaji", meal: 'breakfast', cat: 'bread', protein: 7, iron: 2.4, fibre: 3.2, cost: 40, complement: false, tag: 'C' },
  { id: 'ragidosa', name: "Ragi dosa + peanut chutney", meal: 'breakfast', cat: 'dosa', protein: 7.5, iron: 3.2, fibre: 4, cost: 35, complement: true, tag: 'C', note: "Millet + groundnut" },
  { id: 'chapati', name: "Chapati + sprouted moong usal", meal: 'breakfast', cat: 'bread', protein: 13, iron: 4, fibre: 7, cost: 40, complement: true, tag: 'C', note: "Wheat + sprouted pulse" },
  { id: 'sambar', name: "Rice + sambar meals", meal: 'main', cat: 'rice', protein: 11, iron: 2.8, fibre: 4.5, cost: 55, complement: true, tag: 'C' },
  { id: 'curdrice', name: "Curd rice", meal: 'main', cat: 'curd', protein: 5.5, iron: 0.9, fibre: 0.8, cost: 35, complement: true, tag: 'C' },
  { id: 'friedrice', name: "Veg fried rice", meal: 'main', cat: 'rice', protein: 6, iron: 1.6, fibre: 2, cost: 50, complement: false, tag: 'C' },
  { id: 'ragimudde', name: "Ragi mudde + horse gram saaru", meal: 'main', cat: 'millet', protein: 14, iron: 5.5, fibre: 7.9, cost: 45, complement: true, tag: 'C', note: "Millet + legume" },
];

// Poshan Score, same formula as the app: 70% weighted nutrient fill + 30% weakest nutrient.
export function scoreDish(dish, group = 'mixed', weights = 'equal', factor = 1) {
  const t = TARGETS[group];
  const w = WEIGHTS[weights].w;
  const protein = dish.protein * (dish.complement ? 1 : 0.83) * factor;
  const s = [
    Math.min(protein / t.protein, 1) * 100,
    Math.min((dish.iron * factor) / t.iron, 1) * 100,
    Math.min((dish.fibre * factor) / t.fibre, 1) * 100,
  ];
  const weighted = s[0] * w[0] + s[1] * w[1] + s[2] * w[2];
  const score = 0.7 * weighted + 0.3 * Math.min(...s);
  const band = BAND[dish.tag] || 0.25;
  const at = (f) => {
    const p = dish.protein * (dish.complement ? 1 : 0.83) * f;
    const q = [Math.min(p / t.protein, 1) * 100, Math.min((dish.iron * f) / t.iron, 1) * 100, Math.min((dish.fibre * f) / t.fibre, 1) * 100];
    return 0.7 * (q[0] * w[0] + q[1] * w[1] + q[2] * w[2]) + 0.3 * Math.min(...q);
  };
  return { score, low: at(1 - band), high: at(1 + band), subs: s };
}

// Text embeddings for the dish prompts, precomputed with the same model (Xenova/mobileclip_s0,
// fp32 text encoder) so the browser only downloads and runs the vision encoder. Each vector is
// L2-normalised then stored as int8 + one scale, base64-encoded (512 dims -> 684 chars).
// decode(): base64 -> int8 -> multiply by scale. Cosine error from quantising is ~0.5%.
export const EMB_Q = {
  dosa: { scale: [0.003100, 0.003273], data: ["CQzpBf8G3QX5CgIK7gMRABcMABf5+v8C/gzy9hD99Pbu/gYR9QITDgHmAgAQ/vj96wEC9f4bAfMLCwIBBQL+AwTsC/gI+AsGDQIDAAz9EvUB+P/6AQD6BwgF/wYE5/0UAfUCAA8CBAQCBP39GAACEQcG+AfoC+sDAvIY9wv5DwL49/70Bg7//coAC/v7BPoSCH/59QgEB/35A+fz/gfn9APtCv3tA/r1AQ8HB/zs/QoLDRkH7v8F5/QCAOL4CwD+AQMD//QACwgG+/39Av8EDPoJ/vb4BQIM5fj9B/z8EvD3AvYJCwoI//wOAxUM//v78w8B9P399fAED/r6/f8PAQoS5QMSE/MNBAH9Cuv7/vQA5/39CPHtDoEJD+sD9P0MDQcM/AXo8gYE6wgVCgMF/gQG5PMKBf8FChEL/AcIAR7q7wj9Ag39CvH0EPkIAQb8DBUABAT/DBAE+/nzA/72GigB/RMC/AsD9RUM9Pz7/AT88Bf8Ewb/AvYE/Qf8AQUQAAAB+fsIDPMF8wMPAwT99vX/EfkGIAP/BwH//wD38Q/49OTxDPIE+Rv59Aj5/+cLCQgI9wUT//AbBewC8QIL+AQMBAP6BPn16v/6ER4HDwH5CA389wLzAf8BAvwGBgsH9evrAvf09BMfCAQT9+YC+An3Jg3pAPMDAA35/O8E6g8=", "B/7v//gF4wD7BAgI6g8O9xsL+R7/+fgK8RH49BAKAf7oAv4i+QMXBQDq/AAGAPf+9AMG9gcK//cJAwYJCwQBAfvvBvEO7g3/AwT//Q79BvsF+//+B/kAAAf9AgIH3AAO/PUEBw4AARkPAgH4EwMD/wIC///pEPUBAvgK+gn7C/v+APr0+RoGANEBB/31BQEP+3/z/Q4AB/Tz/+r8Bwrc6/z5EPjx//r69wURCQX09wYMCREA8/kI+fz69u7yDf38Awb9/gH+CgMK6vz8Av0MBPz9BfgBCxAP7fv+BgEBCfn8AwIICw77+AAJAAgE/foF+RP5+vQK+/f7Cf7x9fkHDQcE6gwPEfoJAwAEBOf6Ben89P78AO78C4EDD+4A/fwBBwMD9wP1/wQK9QYDBAH79fz+5fEPBAQCFQcKBQMUBRr6+AMBBQ71BPQICAYCAwH5CwH9Bf38/gv/+QH+BwTlBh8C/Q8B+xQM/A8H/wT3+QQD8BMADAcGBeoL+Qn9AAcD/QoB+vsHD/YE/PwIBwH38vj9DAbzG//8EQcMAQfv7AL++unvBv0C+A7v+AIBAPMF9wMM+w8M+vwQCOoJ7PUN/fkS/gn7/wfw9f/5EzMIAgv3BAj9/QX8Bfj9/fcOBAsJ+u34CPH19hETBQEEAvj99AXhIgP0BPT4AQv+//EJ6wI="] },
  puri: { scale: [0.003560, 0.003050], data: ["CAfgAfUA6v/6CggN7gIK9QsECgv0/QIICwzy9wYL+APq9woK7QoiCAj6/vML//36/PwE+vUH+wcCAQX2AAkDAf/0Awf/+gT+AgoO9goA/P3/BPsA9wgACv//BPz47Qf7/PIHBRv8/AH2APb9C/8EAvv6+QX6//X6AQAN9gr/AfwE8gD5BPwB/dMH/AgECwMAB38A+gwI/fz39uvvDRHm8QYCCwDz9fb86wP8AQD2Awf+DBMK8v4B8wAMC/MGAhMBC/4HAAX5BAMC9v76/P4IBf35/PL4DQoE7v0IDv0FAgD4EQD9/RP/9fIMBwoD//bw8Q/09fAH8/sBBgP///D4/gYPBAQPBAUG/fr5AgL5APkQ8vb7BfT0B4H5CPIB8/8CAv8HAv36+QIAAAgRCuj5+AgD+PMFAfYA/gMDB/0Q/QXx7QkQCAX99fjoDvYF//gJ9hwF+fgE/gP7/wb6EvQCDRYC8wkC7/719gYKCPL59wb97hf9CgD7E/348AT+AAP4/woP/fUBCQwH8/30AAAEDfL8C/oN/P0CDP0J+wEI///87e/mEf31+/7/8wz2/v4M+f8EAwAEAecDA/UI9f38/wYL/gb1BAv58QUNCxIKFP4DDgH2+v8AAPv9/vQS8QoJ9wD5Cvf5/AMB+wcGB/EG/v3vAgD49wf/AAr2/AMJ9QA=", "BwLyDu345AQGBQwc+QoE9AsEEhT5C/4U/wfy9Q8D/frf8woc7f0h+Qfy+O8LAPP5Bf3/7xARBQQF9BD0/AIGAwH3CgAC5gj1/QH/5hIG+vkG+g788/75/wQDC/f54RcT8uoF/xj7/Qf//Av8FwQI/Pf79v7+APgCB/US+v76BvwH5hX0/PX9+Ov4BBP8BAQFCX/+/g4E9AHy9PD2DRfj8BEGDALx9/zw7wYGCQL99PwWCxUK5BYF8Pr9AQ0EFwcSGQj99wzxBQUUAPMK+vcPEAL3+vYA/gEG6/wOC/oTBPvyEPn8AxcC6fIRAwsQAfb3/g/89ej84Oz/EPv7++n8CwMM/f0PCQ8Z/P78BwP1EPUY9vz9AfT4A4H9CPD77gH7/vcADfUBBP77AAMHFer6Cg8T5fD1AvgC/QsNCv4A/REC5AcJBwn69PjNGggA+/cN+xwC8wP58/0B+gT6A/X9AxoJ+/r+7Rn79gURB//w9gD79gz/AQL+DPsD4AcE9gkFAQsJ/PoaAfkJ+Pr5BQIIA+z59wIZA/z1HQIRBhAI8PcF6vXoCfUD9fPk7Qf1AvQK2QQLABkDEPH/BvH9+fsF+vwEA/r/CAcF9AwCFRMJDwP+FQb2BfsE9/8D+v4OAAEG9fnxDO77+wn5B+brCfoL8Pz7DPn79wIH/BD6AAII/AU="] },
  ragidosa: { scale: [0.002830, 0.002243], data: ["CvrhDAP55QT6AgIJ6goHBiQF/h3/Af4P/Av59g8LAv7/BwwREAoXCgXyAf0M+/MC8vgE6/oWCAEYGPz49gEJDv7qEPQP7Qb7Bfz6CgIDGfoA7QL3CAH4DvgBCPoAygUW/fQKCSn9BiARAvP8CAkCFfMF+P7lCtr++/UQ9vsCAQH8+fH2AxYA9M4JBP7+BQoi6n/19gT4+wP6/vf4BgTk9xgFAvvx9vf1BQALCgHnBAsKCxkT3QoB+/sCCe/sAe367w8JBgf7ChTz89z/BQMBBQAQCv//CAD/2fsBBff1Cv4D+fD/CQztAvoPBggH9AL06hER+QD69/cKEAPyAgASEAkM8BgUB/wK+ggGBOb9BfDo5AgICu/+C4IGDwn84/8NCA0E8ffn+v8C8QwNEAP/AQcJ6/QLAvkCEgoA/QoS/xP2/gT+AAP8CPL5GQAC8/31DgnvFgIDCwMA/gX5DgfyGCf7/hD8CAcS/BgQ/AX4/Qz49Az6GgUG+/oC8Q8G/AoSCf8B8O4LEvkACP/5+gf16f//GfUKDQQDJwsJ9gX39xf9AfELFwsD+fz0Au/zBOH7CgL9BQ8O9+QPBuMG+wcY//oNAfYB/gP09QL0ET8EDQz4Bwv3+QL7/f/8AQIIEhIK6O7aAvj3+x0Y//v//d4D8w/yIAT1APL4AQnwAPYC4vw=", "BQD0DfMGwg36BwYM3xgHBC0QDBn9BgEY8Bns7RsDAPfZBAsfBwUgDxXrAQQaAuj26PUJ4AUYEfERGP/57AAJEwToHvgB6/kD/wL1Cw8HDPb99Br4BQDzAfQO/PcDzPshAO4IAx/3DhwO+/f/GhHsI/cS7gDeEN0I9O4V8wgBDQL18P/x/hL9/9X4//sB+QEj9H/48AUB/wDwA+3tAgrd8hvtDQDs+fDuAwkJBwLh7AsdECcT7AD66/X5BtvsFfPwAQwKAQgCDBL17NkCEw0VFP8XBvcECAQMz/kDFwb+Fu75+ekBEw0GAgMM/h4Z8f/m4woX7/bx7uUJEf3kC/0ZChEY2xAcEPYW+AwLAeb/A/D52Pz1E+z0EIIOFPAC4gQOCg0J8wDi9AIA3xAXEQL/BBIT4twSDgf8CR0O+gwE8y/y5Qf5BAn6K+bgLAAB/gfzHRPzFAT3GwYH9ATzDQ/uHSf//iAFAB8Z+yAi9v/86w3x7CDyHwwM//MF/BsE/AMjBvP/5+wNF/X1AAELCfz2ywH/Gff3Jf0ELhIFBgv87hUB9+byDwkD6w73+fLm+uYMDhIL/RIV+ucUDdUN8/4X/uEHFPYC/fn96f//EToLDQfwEAz29gP5+QT3Bv0IBA0K6ufRBvHw9SslBv8T9+gC7wzvLxfqAeHuBAnv+vT/0xA="] },
  chapati: { scale: [0.003272, 0.003151], data: ["FQvVAgD48gP2Cgf+5QAK9AUD/Av1Cv8O/hH1AAUA//jh+wwd/gEUAgjj/fIKBP4G9wQI+O0KBwANEwMB8AUGBgH0BQUN9gT+EQcBAvv3B/MD8Af5Bf/+8QH/CP766wMIA/QACwkJ/woKAfYHCAcPAwP+CP/w+fkECfQa/QYBFfwA8/oCBO/+6NoKCQn19vwGAX8J+gEEAuz3/+TyCwHo8gMAFAPwAvYD9/ULCf70BwkHDBn/+fz+Af4ABvECBQf/CAAQ/QL4BPYPA/H2APsKAP4GAP4EDxH+6QL/I/v4+gT5BPP/BRAG8fgT/w4F+/kB8Pj8+/4PA/YAEwYBDP0IAAoc+AUWBBEQ/Qr99/HwBPMH8/0QCPP2CIH9DPQC7QMRAPsO/fn1+gQF+QkOB/X4/wb+5/X5+wQFBgv+DP0aBRL19ggHCAYAAvXdCfL8AAINCxT7+Qnw+Q34Af3zBP76EjEB/AEKAQ/v8xIABPn19/z28xf+Cfn/Avb26xQDAQkB8AUP+fgDAgL9A/3s+vT9F/T9ERMJCQIIEQAHBv7++/oF4u7wFPr6BQYL+PEAAPQFCPwG/wIJ/PIEAwEE+AAC/wgM+Ab8ARUB7gUCBSUNB/H9CgP9Bv4CAf32AgES8QQMB/vyBfDu+AsFA/8LAeoC+An0AfsD+//6+gX/9AgO+AI=", "/AvaAxP58gvzBAL69gcM/Af/+BH4CwUa8w74+g39DvPX+QsfB/8BARbrB/EKCfkA/gUN7vYNCP0HBwP94gMOEQXzCgEG9vwCEgf6A/31Dfb++wT5DPv56vUBBADr6QkL+/r/BgcQCwwKBP8QDg8VAQL8APj09O8E/+oYA/38Hv/+8P71+Pv+6+X/Cw37+wEJ/n8E/vkIAPzyBur/Agnu6AoADvj0CPf7/AD/A/v6/QMdCxP59/f8Efzv//gACwPyE/sUAxH/Bv8KAvABCPgD//v6/fn1BxEQ7wQAHf79+Af+/vcDAA348vkQ8Aj+8/UT7wX+8v8J/Pn/DwAFDPAQEA0X9QoMBQ8EBhEC9/33B+oR7v0IE/IBAoH9CgAB8QsT/P4H9fL/+wAG+gUIA/0CBvkA3/4D+hQCBQr8CvIXABf5+w0DCA78FO7cD/n8CwD9BCP1AQbx6RIH9wX1Bwno/iEO9wII9B3//AsJCwrz9vX28w4B/PUECfn85REL/Q4G9f4Q+uwHDP77//zs/Pn2GQD5/AYREwgJGQYFCwgP6AAN7Pf9E/76/QIEB/bvAPUF9fgBAP8N/AkJCOsH9vkFAfcU/gYHBQ/88gX/AyENAvz8AQX6B/0B9/f6/gIX/A8EBu/9COz9+AkKD/oNCfkH7wj6CfcJBQH0+QX7+AMQ+P8="] },
  sambar: { scale: [0.003741, 0.003050], data: ["DgjlBAgD7foEC/YC8v4DAQoA/Afz/gEEAhD5AP4H8Aj65wkM9gkhDvoE/vgH/AQA+wAG9vENAgIADwr0/gkBC/vwAv4K+AIA//0F/Qf7AfL7BgQG/fn9EvwC/vv8/gj2AvcDBQ0H/P/z/f/6+P38BfX7AQgCAP0J/wX9Agz+DwgB9v33C/39/d0ABA7u9QMRAn/++AD7BOz7AwL7Dgbz7QEC+gDu/fUI/wIP+wL5AwkDCBII8Pf99PoFDfX0/gMFC/8M9v7+BwED/Pv6AwgI9AcG/QX8D/4N7PsJBff4DA36DPcF/wT6AAAMBAwA9AL19QcQAvMO+AH7DQEL8/QGAvoI+BEPDgQP/voFAvr5BwAD4f0DBfP4D4LyCPz++gIHCQgH/P7/9v8E9gAOAvsD7xQI++cN9v8C+gcGA/QADAj0BAQLBQQFBfP1+/wBAgUE+hgAAfwCAfsABgX/AQj8ChP++f/69v0DAAwD//L+9wr97wvzCwX2Af78BP0EAw4J+wkLBwX7A/j7+QH+APr6C/YBDfwH/AQBGQAHFgED+wcAAAkHAwEC+/gK/gL/8vwTBQUB/QX3AfYLBv0D9QcR8vz+/P7wB/wD+AUICRcIEP4JCwLzCAD5Avv4C/sJ+gEI+Ab58/T+/gb8/PoNBfEB/gDnAP789PgABAT4+wED9AI=", "FhPpAPcH4vb4EgP19gAB/hcG+Q31DgAM9R70+///6xDm5AQc8Q4N+/sDBvYB9Q32+vgF7+4fBf8CEgvq+g8HAfvzBf0F+gD78fwK8Q33/uP9DRQGBfr0CQH88vTqBgXrB/QDEA/zBhT9+fj+B//6AfX4AAcJBQMLBRD1BAoHFwn+5QDwB+/4+eYHAA3r/hQYAn8E7gv7/vb1APf9HQTv7RIH/Qfs+OwB+P8L+P3s8wgQCQ0L7O/19vgOHQsAAxL6EvoT+fb1BQwKBfH6EQb+/wcJ/QH+CwYH8/wPD/v+CQ70C/oOBAX6/fsN+xID6/v66AcO/OoN//78Cv8I9+T7FAIJ8g4UBvgS8vcCBf/1CAUV2vEHCvYEDYH7EQD/9AgEDg0IBPoB9f4G8/sVDfv/+RsM+fAS+vkL/wkNDfIKEwgG/AsUBQ4GEO7cAfkBFgn68hz/8/r0Af4CBQX9Awft9REJ9AAC4wf8/wsCAfL68/305yLw/gL09Pr79AYIBhoFAQoPDAL6BPH58v8K+/3iBfUBEvcL+wr9KgsDFAUA8gsN/BL8AQwCAuUPAQnx9vgHABAGBQX6DvkIAggF/QYD/AT+CAPkD/cL8goQDw0KE/8IC//sCv7yAPH6DfAL9QQL//zz8Or8B/0G/f4LB/YHAvXvAwwG9/b9Av719/0H6gk="] },
  curdrice: { scale: [0.003629, 0.003928], data: ["Bg7U/gcH7v8FDvkO/QMEEAcNART59v8B+wz+AfYRBv/r+AsG+wYMCAz6B/YF+wwF7wj99/kW/QMABQb++QcC/gDyA/US9gL9Af37+QP1CPL5DgUBBf0CAv3yAfrz/fv6+PoPBAn79wPyBwT4+fj2AgX5A/IJDgIECQQBBwr/DQsD8vr9CQX9Bdn8AQ/4/AIRC3/59gD1+fT+BfUDBAnu+Q//BQbr+vsD/gMGDf8A/wkKAAcK6Pj28P0LDgX+/woQAv8E9wj7CA4FA/b9Agj5+gEB+vkEDf4D9v4QFQf/Ff38AQQIAgEF/fcOBgT97/j/+gUFBfQF+wECFPsP+u0CCfwFAQUKCfwV+e0LCPXyC/3/7vkEB/IA/oL+Bf7+7fUHBg0LDwrz/QYF8QUKBe/67hUD/PIGCgn9Avv7APADBA32+QgPCgcH8Pb2B/oKDP8G/CD/Afv3CQQKAf0F9fz6BCMA8f4I+v4B+wkD/AP6/v4B6gj8B/79AvwD+gYBBxT7/AcDCwsMCvn8/gAKB/n0CP77Bv0KAwX9GP8JDwEF9QQE///0/gH2/Pf+AAv69/cQ/goE+gf1Dfz//fb4+v4F8P4KCAP2DPz/9AT9DAoHCwAFBwj+BAEK+fwGAv0I9woB9/z09PcE/AIUAgEH/uf+9AHn//8C9PgCAfz2AQgFAf4=", "Bgjq//EC7QIAAv8B//r+CggF8wX7Af4E7g7/BPkGAgbt/AwSA/4LCQcA//v1AAX/8/wB+PcIAw79CAb1+gIJAwD0Cf0B+/729PX5AAD9BO/4CQ8JBgHyAvryAe3yCfcA//wKAAj0AQz2Bvn/9wHxAQf7APoECQQCCAH+Bf4GCwX+7wL4BAD9/un/+A75/AYNA3/49wP6BPv8Av8DCgnx+wwIAf/4AfwFAP0FA/0A/QcWBP8O9Ab59AEMDAwFBAoKCfv/+QH+BQ4I/uz9+wr8/AYF/wMGCwv8/P0NEgMDB/77/PwO/f8EA/oJ+gID6Pj9/PsM//AAAvgBEfgK/vEFCgD9AAoPBfIK8/kJAv//BgQF9fkAAvgBA4EGAwUG9foEBRMCDAb4/gMG8gMMCfH89hELB/f5BAcGAwf+C/kICwoG+wYMBggIBP3u/gMJB/sA+BcCBPz9AQcFAAQB/Pv5/gwE/P0A7AEH+QYI+Pv/+wP9+wT4CgL9+fUG9AUECQ8D/vwBCAsHAv/u/AMDA/jw+wj/B/z8+gEGGQUIEgEE+QsKBQL39wz4B/j9Cf76/PsH+g0JBAP3DvoAAAP8/wIM+/cFFQb4CvsI+QEABQcDDAUJAwP7B/0G+PcDCfsM+wsC+f76/vQAAwIS+vEH/PYFBv37/gIIAfUBBf4EAQQG+v8="] },
  friedrice: { scale: [0.003857, 0.003263], data: ["BRPfAgIHAP0DA/oCAf8CAAH8AADx/v8K+wn5BP/+/v/s9wgZ/w4XDAL/+wDzBQUC8QcA/P4Q/wH3BvoJ9gUBDfzx8vgP+/j6APvz+g35CQQCBgoHAvsB9vAJBAD/A/4P//z+BQgD9fz8AAkA+fsG/v8HA/sF7/4E/wwC/wP7CwIE9/j9AwADAOH/BAP2+v8I/X/7BPz4A/gI/f8DAhD9A/oAAPrz/f72/vYCCv8C9g0KCgsK9v//9AsDAwIE//j/CwQG+fACC/8FAPH7BgkDAAwG+QgACgD+9P4S/PcCBgf8AP4I///5+/YNDwP9//sE9hQQDv79BwcBEPj9AvIB/v33CAMJB/sPBPsHBvb0Bf8L9fID/fL9D4L4CAP69PcFAv4GAvz6/wAFCPgJB/f39Ab+6/MAAvMQCv0F+vP+/QQI/Pz+CwUD9/r6Avb7BAIPACYA/wQM+gwBAwIB+gn5DRr9AAP5/foF/gb++vkSAAcI/AX2Avz4CfX6A//+Bw/0DQUFBwgCCu4AC/z1/wT9A/T3Bv0BBgMDDv3+Dg348AEJCQoIAAAE/Pv9AAgJ9v4D8AMF////BfYA9An5/AcR/QYNB/78AgoI/QXzCQIKDvAK+wP9Cv76Afv6/gYGBPoC9QPzAQEG/woC9Rb++vgF+QDl+fT9A/4D/w4M9QMJAAk=", "FA3xDPb8BAcA/wL3BgYDBAEDA/XxBPcH9Anx/wH7B/jw7wcl8P4a+w8hAQDfAgcI8gH79gAKAvzwC/v/9wn//vv39v/z+/QF7PLw5QoG9PwGAxQW/Qj/Aev7APUBDPUL/wECBxfpCwT/9QX++wH/CfUC/vwO+wkED/oF8QD7AwwC6QT4BvEB+fH+DQf69v0G+n/8/QH7EO4FCfkFBhPx+fgKC/H38AL5Au8VEwT59wYX/wwG+AP37gQQCAwQBwgL//4L+vj9BwUM5eX6CRj++Qz9AgUDCQMB6QMPEgj3CBT4A+8SBf8BB/MKCwz9A/TtAggYEuAB/fMADgYK+PL5Cvr2AA8XAQAR8gYN+Af6CP4P9O36+vb/BYL6CgL59Qj9CfQEAwDuABEJBfUOBf8A+BcK9vH/9vMGCf8C/vwPCw0E9/wZBwgFBfvZAvD7DwAY+DEJ+PoF9Qr5BAj2+//++BD3DgD18gAG+gMC/eoJBAH/8f////z5+vb+BAv3/A7wDg0R/gL7Bu0JBAD2BP/7+gb8/AX+/QQCJPIBDRcC9AH/ABsA+v0L9vAFDQ0G8Pz88QMEC+/1AfQG9BsZ7f0I/gQIAvL4AvwL+QH99/4DDPYL9Ar4Dvj7D/r0EPX++wj7//v6AfoPCQkA+v78BvX+DvX4CAD+DPsBCwIU+QQD8gw="] },
  ragimudde: { scale: [0.003596, 0.003179], data: ["+vvaEv7/DAEHAwAU8P79CA77Aw/8//0RBwb0/QYOCAv0AgwEBgcZEP36AfYI+/oN/vwA9AAJEAkKDwH56f0N+wDxDQH69f7/BQP2/Pf8EAUA+wP8/gj2FfkDCe7o5gYK9wQIAxEE/BAFAff5BAX/DPP8A/z7+fP+9gcG//sJAPsD7vj9BwL9AuMJ+f76A/8Q/H8E//nzAPoD/fj9Bf/8ARYH+gTy8v35AgQH+//6/wQGDQcK5/z7CwL5CAr7+AAC9gUD/hgDBBD6+OAE/QQACAEEAgT8BQXv5fkGBPgBEAAIAPn+BPz1/vwLDQH+8wD4+wgG/P//AgYIEf77Af0HAgMC/A8B/AIE+/4L/PH8Dv/98AMGAvT//IL0Agr85/sG+Av+DAL2AwgKAwoBB/z3BgID9O0D9fT+Afn8AvwJAwAF9gcGCPgD+frqCQcB/f4EBRX8B/8J/vkG/wkDBPrzCR/8BAQECf/99Q4GAQD5/gcG8gH9EwAH/wP//hEE9wwLC/cD++8BAwX9BATrAQD3/fL9DfkG+PcFKP8I9P8F/hUC/wcLGBX6+fAB+vz4A/MCCw/0Cg34+eP8/gLtA/8CCQADAPkABAAF+f4ECx4KAAYFAQH7/QIC/A34/QoPCAwA6Pvv+/UAAA789/QC/ugE+gT79gIB+vr3+gH1B/779fc=", "+/fgHAMG/AL8/fsY7wj9Bxb5CBX+EQASAwr2CgYSBwvw/A39AwMZBvX5BQAX/AAF/vj+7/74FggMDQnv7/8V+gT1DQD86gb5AgH7+QDyGAMAAQD9AQD1Fv3/Ce7T1QkG9gICAwP//Qz//ev2DgkDC+H3Bfn+9e4B+P0MB/0PDvwJ2gL9Bv34AfQG+QHvBQAS+38B+fvsAvn9/Ab3BQb28xcI+Pz38Pb2AAYM/P4BAQgVDAgV+P7+FgH6CgsCAvkA9gAC/yACABAA8+IICgQBBwT5+//4AgL44/kLB/kCEQULAfMGAf3m9wAJEQgB8Pj+/gr+8fUB/f/5FAMFBPUGCQb+/goBAwf8+AQJAfj/CwAD6wQDB/MA+oH2/w372/gB+RP+Av/7BgQEAAQCCPf4Cw0C+vAB7On9+AABDP4ICwr38AkKBwP//frWCAME/foRCSD1DP3/8/T//g0BEfnxBRYBAgAI/RH/7wwHAgP59Av87v71AvkDAA4A9hEF+RARC/YJA+0HBA0B/wr5A/X0Be78CvgJ8P8BOAQS9gAJ+xEG9gUHHxj/APf9/QH8/ewFBg77ChLx/+z3BPHy/v0DCfkE+wD+BfoK8P8EDhgTBRMEBwHy9wEQ9g3++Q0TBxQB6wD3/u72/w7+AOj//+0P/Pv07AIC9vn5+wD1BgP79PQ="] },
};

export function decodeEmbeddings() {
  const out = {};
  for (const [id, e] of Object.entries(EMB_Q)) {
    out[id] = e.data.map((b64, i) => {
      const bin = atob(b64);
      const v = new Float32Array(bin.length);
      const s = e.scale[i];
      for (let k = 0; k < bin.length; k++) {
        const byte = bin.charCodeAt(k);
        const val = byte > 127 ? byte - 256 : byte;
        v[k] = val * s;
      }
      return v;
    });
  }
  return out;
}
