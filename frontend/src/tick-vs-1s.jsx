import React from "react";
import { createRoot } from "react-dom/client";
import {
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./tick-vs-1s.css";

/** 2-min MNQ close + developing RTH profile (POC/VAH/VAL) 2026-07-31. */
const PRICE = [
  { t: "09:30", px: 28626.5, poc: 28600.0, vah: 28625.25, val: 28585.5 }, { t: "09:32", px: 28686.75, poc: 28688.0, vah: 28696.25, val: 28604.75 }, { t: "09:34", px: 28708.0, poc: 28688.0, vah: 28725.75, val: 28617.5 },
  { t: "09:36", px: 28659.5, poc: 28650.0, vah: 28719.25, val: 28634.5 }, { t: "09:38", px: 28562.75, poc: 28600.0, vah: 28681.75, val: 28547.5 }, { t: "09:40", px: 28525.0, poc: 28600.0, vah: 28674.75, val: 28518.75 },
  { t: "09:42", px: 28470.75, poc: 28600.0, vah: 28687.5, val: 28514.25 }, { t: "09:44", px: 28433.0, poc: 28600.0, vah: 28708.75, val: 28514.25 }, { t: "09:46", px: 28380.5, poc: 28600.0, vah: 28725.0, val: 28482.5 },
  { t: "09:48", px: 28359.25, poc: 28600.0, vah: 28725.0, val: 28451.5 }, { t: "09:50", px: 28392.25, poc: 28600.0, vah: 28725.0, val: 28431.5 }, { t: "09:52", px: 28321.5, poc: 28350.0, vah: 28604.0, val: 28309.25 },
  { t: "09:54", px: 28361.0, poc: 28350.0, vah: 28597.5, val: 28295.75 }, { t: "09:56", px: 28374.0, poc: 28400.0, vah: 28590.25, val: 28295.75 }, { t: "09:58", px: 28359.5, poc: 28350.0, vah: 28585.5, val: 28295.75 },
  { t: "10:00", px: 28325.5, poc: 28350.0, vah: 28575.5, val: 28294.5 }, { t: "10:02", px: 28281.25, poc: 28350.0, vah: 28565.0, val: 28266.0 }, { t: "10:04", px: 28250.75, poc: 28350.0, vah: 28557.75, val: 28224.75 },
  { t: "10:06", px: 28190.25, poc: 28350.0, vah: 28563.0, val: 28203.5 }, { t: "10:08", px: 28154.5, poc: 28350.0, vah: 28589.0, val: 28203.5 }, { t: "10:10", px: 28168.75, poc: 28350.0, vah: 28604.75, val: 28203.5 },
  { t: "10:12", px: 28119.0, poc: 28350.0, vah: 28626.25, val: 28203.5 }, { t: "10:14", px: 28124.0, poc: 28350.0, vah: 28648.5, val: 28203.5 }, { t: "10:16", px: 28136.5, poc: 28350.0, vah: 28664.5, val: 28203.5 },
  { t: "10:18", px: 28177.0, poc: 28350.0, vah: 28502.0, val: 28115.75 }, { t: "10:20", px: 28204.25, poc: 28350.0, vah: 28502.0, val: 28119.5 }, { t: "10:22", px: 28231.5, poc: 28350.0, vah: 28502.0, val: 28122.5 },
  { t: "10:24", px: 28195.0, poc: 28350.0, vah: 28502.0, val: 28126.0 }, { t: "10:26", px: 28226.75, poc: 28177.25, vah: 28432.0, val: 28082.5 }, { t: "10:28", px: 28250.75, poc: 28177.25, vah: 28424.75, val: 28082.5 },
  { t: "10:30", px: 28251.25, poc: 28177.25, vah: 28430.25, val: 28104.5 }, { t: "10:32", px: 28229.75, poc: 28240.0, vah: 28421.25, val: 28104.75 }, { t: "10:34", px: 28280.75, poc: 28240.0, vah: 28413.25, val: 28105.25 },
  { t: "10:36", px: 28277.25, poc: 28240.0, vah: 28408.0, val: 28105.5 }, { t: "10:38", px: 28270.25, poc: 28240.0, vah: 28405.0, val: 28105.5 }, { t: "10:40", px: 28249.75, poc: 28240.0, vah: 28402.75, val: 28105.5 },
  { t: "10:42", px: 28258.75, poc: 28240.0, vah: 28400.0, val: 28105.5 }, { t: "10:44", px: 28250.25, poc: 28240.0, vah: 28397.75, val: 28105.5 }, { t: "10:46", px: 28278.5, poc: 28240.0, vah: 28395.5, val: 28106.25 },
  { t: "10:48", px: 28333.25, poc: 28240.0, vah: 28393.75, val: 28108.5 }, { t: "10:50", px: 28340.0, poc: 28240.0, vah: 28391.5, val: 28108.5 }, { t: "10:52", px: 28337.0, poc: 28240.0, vah: 28390.25, val: 28108.5 },
  { t: "10:54", px: 28276.25, poc: 28270.0, vah: 28388.75, val: 28110.0 }, { t: "10:56", px: 28309.5, poc: 28270.0, vah: 28387.0, val: 28110.75 }, { t: "10:58", px: 28307.75, poc: 28270.0, vah: 28406.0, val: 28133.0 },
  { t: "11:00", px: 28291.25, poc: 28270.0, vah: 28406.0, val: 28134.5 }, { t: "11:02", px: 28289.5, poc: 28270.0, vah: 28406.0, val: 28136.25 }, { t: "11:04", px: 28301.25, poc: 28270.0, vah: 28406.0, val: 28138.25 },
  { t: "11:06", px: 28303.25, poc: 28270.0, vah: 28406.0, val: 28140.0 }, { t: "11:08", px: 28277.25, poc: 28270.0, vah: 28406.0, val: 28141.75 }, { t: "11:10", px: 28232.0, poc: 28270.0, vah: 28406.0, val: 28144.25 },
  { t: "11:12", px: 28276.0, poc: 28270.0, vah: 28406.0, val: 28147.0 }, { t: "11:14", px: 28307.25, poc: 28270.0, vah: 28406.0, val: 28150.0 }, { t: "11:16", px: 28253.25, poc: 28270.0, vah: 28406.0, val: 28152.0 },
  { t: "11:18", px: 28260.5, poc: 28270.0, vah: 28406.0, val: 28153.75 }, { t: "11:20", px: 28222.5, poc: 28270.0, vah: 28406.0, val: 28156.0 }, { t: "11:22", px: 28219.0, poc: 28270.0, vah: 28406.0, val: 28158.5 },
  { t: "11:24", px: 28178.25, poc: 28270.0, vah: 28405.5, val: 28160.75 }, { t: "11:26", px: 28134.0, poc: 28270.0, vah: 28384.5, val: 28139.75 }, { t: "11:28", px: 28151.5, poc: 28270.0, vah: 28384.5, val: 28139.5 },
  { t: "11:30", px: 28150.0, poc: 28270.0, vah: 28358.75, val: 28120.0 }, { t: "11:32", px: 28143.0, poc: 28270.0, vah: 28357.75, val: 28120.0 }, { t: "11:34", px: 28190.0, poc: 28270.0, vah: 28352.0, val: 28114.5 },
  { t: "11:36", px: 28217.75, poc: 28270.0, vah: 28350.75, val: 28114.5 }, { t: "11:38", px: 28235.25, poc: 28270.0, vah: 28349.0, val: 28114.5 }, { t: "11:40", px: 28180.0, poc: 28270.0, vah: 28347.0, val: 28114.5 },
  { t: "11:42", px: 28201.25, poc: 28270.0, vah: 28346.0, val: 28115.75 }, { t: "11:44", px: 28204.5, poc: 28270.0, vah: 28346.0, val: 28117.25 }, { t: "11:46", px: 28178.5, poc: 28270.0, vah: 28346.0, val: 28118.75 },
  { t: "11:48", px: 28193.75, poc: 28270.0, vah: 28346.0, val: 28120.0 }, { t: "11:50", px: 28252.0, poc: 28270.0, vah: 28346.0, val: 28121.75 }, { t: "11:52", px: 28253.5, poc: 28250.0, vah: 28346.0, val: 28123.0 },
  { t: "11:54", px: 28272.5, poc: 28270.0, vah: 28346.0, val: 28124.5 }, { t: "11:56", px: 28283.0, poc: 28270.0, vah: 28346.0, val: 28125.25 }, { t: "11:58", px: 28273.75, poc: 28270.0, vah: 28346.0, val: 28126.75 },
  { t: "12:00", px: 28287.25, poc: 28270.0, vah: 28344.25, val: 28126.75 }, { t: "12:02", px: 28287.0, poc: 28270.0, vah: 28343.0, val: 28126.75 }, { t: "12:04", px: 28273.75, poc: 28270.0, vah: 28342.5, val: 28127.25 },
  { t: "12:06", px: 28258.75, poc: 28270.0, vah: 28342.5, val: 28128.5 }, { t: "12:08", px: 28274.75, poc: 28270.0, vah: 28342.5, val: 28129.5 }, { t: "12:10", px: 28294.0, poc: 28275.0, vah: 28342.5, val: 28130.5 },
  { t: "12:12", px: 28303.25, poc: 28275.0, vah: 28342.5, val: 28131.5 }, { t: "12:14", px: 28265.5, poc: 28275.0, vah: 28342.5, val: 28132.5 }, { t: "12:16", px: 28290.5, poc: 28270.0, vah: 28342.5, val: 28133.25 },
  { t: "12:18", px: 28292.0, poc: 28270.0, vah: 28342.5, val: 28133.75 }, { t: "12:20", px: 28303.25, poc: 28270.0, vah: 28342.5, val: 28134.5 }, { t: "12:22", px: 28318.75, poc: 28270.0, vah: 28342.5, val: 28135.0 },
  { t: "12:24", px: 28313.75, poc: 28270.0, vah: 28342.5, val: 28136.0 }, { t: "12:26", px: 28323.25, poc: 28270.0, vah: 28342.5, val: 28136.75 }, { t: "12:28", px: 28364.0, poc: 28270.0, vah: 28346.0, val: 28138.0 },
  { t: "12:30", px: 28376.25, poc: 28270.0, vah: 28346.0, val: 28135.5 }, { t: "12:32", px: 28386.0, poc: 28270.0, vah: 28346.0, val: 28134.0 }, { t: "12:34", px: 28383.0, poc: 28270.0, vah: 28346.0, val: 28132.5 },
  { t: "12:36", px: 28370.0, poc: 28270.0, vah: 28346.0, val: 28130.75 }, { t: "12:38", px: 28363.5, poc: 28270.0, vah: 28346.0, val: 28129.0 }, { t: "12:40", px: 28329.75, poc: 28270.0, vah: 28378.5, val: 28161.5 },
  { t: "12:42", px: 28326.25, poc: 28270.0, vah: 28377.75, val: 28161.5 }, { t: "12:44", px: 28326.0, poc: 28270.0, vah: 28377.25, val: 28161.5 }, { t: "12:46", px: 28345.0, poc: 28270.0, vah: 28380.5, val: 28166.75 },
  { t: "12:48", px: 28348.0, poc: 28270.0, vah: 28380.0, val: 28166.75 }, { t: "12:50", px: 28371.25, poc: 28270.0, vah: 28379.5, val: 28167.0 }, { t: "12:52", px: 28368.25, poc: 28270.0, vah: 28379.0, val: 28167.0 },
  { t: "12:54", px: 28366.5, poc: 28270.0, vah: 28378.5, val: 28167.0 }, { t: "12:56", px: 28385.25, poc: 28270.0, vah: 28378.5, val: 28167.0 }, { t: "12:58", px: 28366.75, poc: 28270.0, vah: 28379.0, val: 28167.0 },
  { t: "13:00", px: 28406.0, poc: 28270.0, vah: 28379.75, val: 28167.0 }, { t: "13:02", px: 28406.0, poc: 28270.0, vah: 28380.5, val: 28167.0 }, { t: "13:04", px: 28397.25, poc: 28270.0, vah: 28381.25, val: 28167.0 },
  { t: "13:06", px: 28369.0, poc: 28270.0, vah: 28381.75, val: 28167.0 }, { t: "13:08", px: 28378.75, poc: 28270.0, vah: 28381.25, val: 28167.0 }, { t: "13:10", px: 28402.0, poc: 28270.0, vah: 28382.25, val: 28167.0 },
  { t: "13:12", px: 28401.5, poc: 28270.0, vah: 28383.0, val: 28167.0 }, { t: "13:14", px: 28412.5, poc: 28270.0, vah: 28384.5, val: 28167.0 }, { t: "13:16", px: 28399.75, poc: 28270.0, vah: 28385.5, val: 28167.0 },
  { t: "13:18", px: 28417.25, poc: 28270.0, vah: 28386.25, val: 28167.0 }, { t: "13:20", px: 28409.25, poc: 28270.0, vah: 28387.25, val: 28166.75 }, { t: "13:22", px: 28429.5, poc: 28270.0, vah: 28387.25, val: 28165.25 },
  { t: "13:24", px: 28461.5, poc: 28270.0, vah: 28387.75, val: 28163.0 }, { t: "13:26", px: 28455.75, poc: 28270.0, vah: 28390.0, val: 28163.0 }, { t: "13:28", px: 28462.25, poc: 28270.0, vah: 28391.5, val: 28163.0 },
  { t: "13:30", px: 28461.25, poc: 28270.0, vah: 28392.0, val: 28162.0 }, { t: "13:32", px: 28481.25, poc: 28270.0, vah: 28393.25, val: 28161.5 }, { t: "13:34", px: 28485.5, poc: 28270.0, vah: 28395.0, val: 28161.5 },
  { t: "13:36", px: 28498.25, poc: 28270.0, vah: 28396.25, val: 28161.5 }, { t: "13:38", px: 28455.0, poc: 28270.0, vah: 28398.25, val: 28161.5 }, { t: "13:40", px: 28456.5, poc: 28270.0, vah: 28399.75, val: 28161.5 },
  { t: "13:42", px: 28460.0, poc: 28270.0, vah: 28400.5, val: 28161.5 }, { t: "13:44", px: 28451.5, poc: 28270.0, vah: 28401.5, val: 28161.5 }, { t: "13:46", px: 28435.0, poc: 28270.0, vah: 28402.5, val: 28161.5 },
  { t: "13:48", px: 28421.25, poc: 28270.0, vah: 28403.75, val: 28161.5 }, { t: "13:50", px: 28448.75, poc: 28270.0, vah: 28404.75, val: 28161.5 }, { t: "13:52", px: 28442.25, poc: 28270.0, vah: 28406.0, val: 28161.5 },
  { t: "13:54", px: 28450.5, poc: 28270.0, vah: 28407.0, val: 28161.5 }, { t: "13:56", px: 28446.25, poc: 28270.0, vah: 28408.25, val: 28161.25 }, { t: "13:58", px: 28429.0, poc: 28270.0, vah: 28408.25, val: 28160.0 },
  { t: "14:00", px: 28446.75, poc: 28270.0, vah: 28408.25, val: 28157.75 }, { t: "14:02", px: 28429.75, poc: 28270.0, vah: 28408.25, val: 28156.75 }, { t: "14:04", px: 28426.0, poc: 28270.0, vah: 28408.25, val: 28155.5 },
  { t: "14:06", px: 28433.0, poc: 28270.0, vah: 28408.25, val: 28154.0 }, { t: "14:08", px: 28429.0, poc: 28270.0, vah: 28408.25, val: 28153.25 }, { t: "14:10", px: 28403.25, poc: 28270.0, vah: 28408.25, val: 28152.75 },
  { t: "14:12", px: 28407.25, poc: 28270.0, vah: 28408.5, val: 28153.25 }, { t: "14:14", px: 28417.75, poc: 28270.0, vah: 28413.25, val: 28156.5 }, { t: "14:16", px: 28423.0, poc: 28270.0, vah: 28413.25, val: 28155.0 },
  { t: "14:18", px: 28427.75, poc: 28270.0, vah: 28413.25, val: 28153.75 }, { t: "14:20", px: 28437.5, poc: 28270.0, vah: 28413.25, val: 28152.75 }, { t: "14:22", px: 28436.0, poc: 28270.0, vah: 28413.25, val: 28152.0 },
  { t: "14:24", px: 28418.5, poc: 28270.0, vah: 28413.25, val: 28151.0 }, { t: "14:26", px: 28419.5, poc: 28270.0, vah: 28413.5, val: 28150.5 }, { t: "14:28", px: 28422.25, poc: 28270.0, vah: 28413.5, val: 28150.0 },
  { t: "14:30", px: 28438.25, poc: 28270.0, vah: 28413.5, val: 28149.25 }, { t: "14:32", px: 28437.75, poc: 28270.0, vah: 28413.5, val: 28148.75 }, { t: "14:34", px: 28427.75, poc: 28270.0, vah: 28413.5, val: 28147.75 },
  { t: "14:36", px: 28425.75, poc: 28270.0, vah: 28413.5, val: 28147.0 }, { t: "14:38", px: 28426.25, poc: 28270.0, vah: 28413.5, val: 28146.5 }, { t: "14:40", px: 28429.5, poc: 28270.0, vah: 28413.5, val: 28145.75 },
  { t: "14:42", px: 28435.25, poc: 28270.0, vah: 28413.5, val: 28145.25 }, { t: "14:44", px: 28440.75, poc: 28270.0, vah: 28413.5, val: 28144.75 }, { t: "14:46", px: 28430.5, poc: 28270.0, vah: 28413.5, val: 28144.25 },
  { t: "14:48", px: 28447.75, poc: 28270.0, vah: 28413.5, val: 28143.5 }, { t: "14:50", px: 28455.75, poc: 28270.0, vah: 28413.5, val: 28142.75 }, { t: "14:52", px: 28450.75, poc: 28270.0, vah: 28413.5, val: 28142.0 },
  { t: "14:54", px: 28429.5, poc: 28270.0, vah: 28413.5, val: 28141.25 }, { t: "14:56", px: 28429.25, poc: 28270.0, vah: 28413.5, val: 28140.25 }, { t: "14:58", px: 28433.75, poc: 28270.0, vah: 28413.5, val: 28139.25 },
  { t: "15:00", px: 28438.0, poc: 28270.0, vah: 28413.5, val: 28138.0 }, { t: "15:02", px: 28429.75, poc: 28270.0, vah: 28413.5, val: 28136.75 }, { t: "15:04", px: 28428.5, poc: 28270.0, vah: 28430.25, val: 28161.5 },
  { t: "15:06", px: 28422.0, poc: 28270.0, vah: 28430.0, val: 28161.5 }, { t: "15:08", px: 28428.0, poc: 28430.0, vah: 28469.0, val: 28214.75 }, { t: "15:10", px: 28426.75, poc: 28430.0, vah: 28469.0, val: 28215.0 },
  { t: "15:12", px: 28436.0, poc: 28430.0, vah: 28469.0, val: 28215.5 }, { t: "15:14", px: 28442.0, poc: 28430.0, vah: 28469.0, val: 28215.75 }, { t: "15:16", px: 28454.75, poc: 28430.0, vah: 28469.0, val: 28216.0 },
  { t: "15:18", px: 28485.0, poc: 28430.0, vah: 28469.25, val: 28215.5 }, { t: "15:20", px: 28488.0, poc: 28430.0, vah: 28469.25, val: 28214.25 }, { t: "15:22", px: 28479.0, poc: 28430.0, vah: 28469.25, val: 28213.25 },
  { t: "15:24", px: 28466.0, poc: 28430.0, vah: 28472.5, val: 28214.75 }, { t: "15:26", px: 28472.5, poc: 28430.0, vah: 28474.25, val: 28215.5 }, { t: "15:28", px: 28475.25, poc: 28430.0, vah: 28478.0, val: 28217.25 },
  { t: "15:30", px: 28450.75, poc: 28430.0, vah: 28487.75, val: 28224.75 }, { t: "15:32", px: 28451.0, poc: 28430.0, vah: 28487.75, val: 28225.25 }, { t: "15:34", px: 28465.25, poc: 28430.0, vah: 28487.75, val: 28225.5 },
  { t: "15:36", px: 28462.75, poc: 28430.0, vah: 28487.75, val: 28225.75 }, { t: "15:38", px: 28458.75, poc: 28430.0, vah: 28487.75, val: 28226.0 }, { t: "15:40", px: 28437.75, poc: 28430.0, vah: 28487.75, val: 28226.25 },
  { t: "15:42", px: 28473.5, poc: 28430.0, vah: 28487.75, val: 28226.75 }, { t: "15:44", px: 28485.5, poc: 28430.0, vah: 28492.0, val: 28228.5 }, { t: "15:46", px: 28484.0, poc: 28430.0, vah: 28492.0, val: 28228.0 },
  { t: "15:48", px: 28509.0, poc: 28430.0, vah: 28492.25, val: 28228.0 }, { t: "15:50", px: 28482.0, poc: 28430.0, vah: 28493.25, val: 28227.75 }, { t: "15:52", px: 28512.0, poc: 28430.0, vah: 28494.0, val: 28227.5 },
  { t: "15:54", px: 28471.75, poc: 28430.0, vah: 28494.0, val: 28226.75 }, { t: "15:56", px: 28457.5, poc: 28430.0, vah: 28494.0, val: 28227.25 }, { t: "15:58", px: 28402.5, poc: 28430.0, vah: 28492.0, val: 28227.5 },
];

const TICK = [
  {
    t: "10:18", px: 28203.5, et: "10:19:09", dir: "long", net: 77.5,
    exit: "TP1 10:22 → BE stop 10:24",
    note: "Long at tick VAL 28203.50 after brief reclaim then re-cross down",
  },
  {
    t: "11:26", px: 28161.25, et: "11:26:18", dir: "long", net: 616.5,
    exit: "TP1 11:35 → trailed stop 13:24 @ 28430",
    note: "Long at tick VAL 28161.25 — the clean VAL bounce",
  },
  {
    t: "14:10", px: 28408.25, et: "14:11:22", dir: "short", net: -243,
    exit: "Both lots stop 15:18 @ 28468.50",
    note: "Short at tick VAH 28408.25 — failed fade, stopped out higher",
  },
];

const OHLC = [
  {
    t: "10:22", px: 28240, et: "10:22:24", dir: "long", net: -252,
    exit: "Stop 10:24 @ 28177.50",
    note: "1s-VA long (not on tick VAL — chart VA is tick-only)",
  },
  {
    t: "11:10", px: 28245.25, et: "11:11:24", dir: "long", net: 75.5,
    exit: "TP1 11:14 → BE stop 11:16",
    note: "1s-VA long near tick POC by coincidence",
  },
  {
    t: "11:38", px: 28228.75, et: "11:38:02", dir: "long", net: -250,
    exit: "Stop 11:42 @ 28166.75",
    note: "1s-VA long; looks mid-band vs tick VA",
  },
  {
    t: "12:34", px: 28388.75, et: "12:35:45", dir: "short", net: 77,
    exit: "TP1 12:41 → BE stop 12:58",
    note: "Short — TP1 then BE scratch on runner",
  },
];

function money(n) {
  const sign = n < 0 ? "-" : "+";
  return `${sign}$${Math.abs(n).toFixed(0)}`;
}

function Chart() {
  return (
    <ResponsiveContainer width="100%" height={460}>
      <ComposedChart data={PRICE} margin={{ top: 28, right: 16, left: 8, bottom: 8 }}>
        <CartesianGrid stroke="rgba(255,255,255,0.08)" vertical={false} />
        <XAxis
          dataKey="t"
          tick={{ fill: "#9aa3b2", fontSize: 11 }}
          ticks={["09:30", "10:15", "11:00", "12:00", "13:00", "14:00", "15:00", "15:58"]}
          stroke="rgba(255,255,255,0.2)"
        />
        <YAxis
          domain={["dataMin - 20", "dataMax + 20"]}
          tick={{ fill: "#9aa3b2", fontSize: 11 }}
          stroke="rgba(255,255,255,0.2)"
          width={56}
        />
        <Tooltip
          contentStyle={{
            background: "#141820",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: 8,
          }}
          labelStyle={{ color: "#c8d0dc" }}
          formatter={(value, name) => [Number(value).toFixed(2), name]}
        />
        <Legend />
        <Line
          type="stepAfter"
          dataKey="vah"
          name="VAH"
          stroke="#f0b429"
          strokeDasharray="6 4"
          dot={false}
          strokeWidth={1.5}
          isAnimationActive={false}
        />
        <Line
          type="stepAfter"
          dataKey="val"
          name="VAL"
          stroke="#5b8def"
          strokeDasharray="6 4"
          dot={false}
          strokeWidth={1.5}
          isAnimationActive={false}
        />
        <Line
          type="stepAfter"
          dataKey="poc"
          name="POC"
          stroke="#c4b5fd"
          strokeDasharray="2 4"
          dot={false}
          strokeWidth={1.25}
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="px"
          name="MNQ 2-min close"
          stroke="#8b95a8"
          dot={false}
          strokeWidth={1.75}
          isAnimationActive={false}
        />
        {TICK.map((tr) => (
          <ReferenceDot
            key={`tick-${tr.et}`}
            x={tr.t}
            y={tr.px}
            r={6}
            fill="#3dd68c"
            stroke="#0f1a14"
            strokeWidth={2}
            label={{
              value: `tick ${tr.dir[0].toUpperCase()} ${money(tr.net)}`,
              position: "bottom",
              fill: "#3dd68c",
              fontSize: 11,
            }}
          />
        ))}
        {OHLC.map((tr) => (
          <ReferenceDot
            key={`ohlc-${tr.et}`}
            x={tr.t}
            y={tr.px}
            r={7}
            fill="transparent"
            stroke="#f87171"
            strokeWidth={2.5}
            label={{
              value: `1s ${tr.dir[0].toUpperCase()} ${money(tr.net)}`,
              position: "top",
              fill: "#f87171",
              fontSize: 11,
            }}
          />
        ))}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function App() {
  const rows = [
    ...TICK.map((r) => ({ ...r, arm: "Tick" })),
    ...OHLC.map((r) => ({ ...r, arm: "1s OHLC" })),
  ].sort((a, b) => a.et.localeCompare(b.et));

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">Research · localhost</p>
        <h1>MNQ 2026-07-31 — tick vs 1s OHLC</h1>
        <p className="lede">
          Rule: after crossing below POC, arm long and buy a dip back through VAL;
          after crossing above POC, arm short and sell a rally through VAH. Dots are
          entries only. Gold/blue/lavender = <em>tick</em> developing VAH/VAL/POC —
          1s trades used a different synthetic VA, so red rings can look “wrong”
          against these lines.
        </p>
        <div className="stats">
          <div className="stat good">
            <strong>+$451</strong>
            <span>Tick · 3 trades</span>
          </div>
          <div className="stat bad">
            <strong>−$350</strong>
            <span>1s OHLC · 4 trades</span>
          </div>
          <div className="stat bad">
            <strong>−$673</strong>
            <span>1s close-only · 4</span>
          </div>
        </div>
      </header>

      <section className="panel">
        <h2>Session price with VA + entry markers</h2>
        <Chart />
        <p className="caption">
          Longs fire near developing VAL; shorts near developing VAH. Entry window
          starts ~10:15 ET. Profile updates on RTH volume only.
        </p>
      </section>

      <section className="panel callout">
        <h2>Why the 1s dots look insane on this chart</h2>
        <p>
          Tick longs at 10:19 and 11:26 sit exactly on tick VAL. The red 1s longs
          are VAL-crosses on the <em>1s synthetic profile</em> (volume on close only),
          so they do not have to sit on the blue tick VAL line. Plotting them here
          is for timing/PnL contrast — not for judging their VA location.
        </p>
      </section>

      <section className="panel">
        <h2>Entry list</h2>
        <table>
          <thead>
            <tr>
              <th>Arm</th>
              <th>Entry ET</th>
              <th>Side</th>
              <th>Price</th>
              <th>Net</th>
              <th>Exit</th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.arm}-${r.et}`}>
                <td className={r.arm === "Tick" ? "good" : "bad"}>{r.arm}</td>
                <td>{r.et}</td>
                <td>{r.dir}</td>
                <td className="num">{r.px.toFixed(2)}</td>
                <td className={`num ${r.net >= 0 ? "good" : "bad"}`}>{money(r.net)}</td>
                <td>{r.exit}</td>
                <td>{r.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <p className="foot">
        Data from <code>output/compare_tick_vs_1s_ohlc/</code>. Open at{" "}
        <code>http://localhost:3000/tick-vs-1s.html</code>
      </p>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
