#!/usr/bin/env bash
# Энэ ажиллагаа юу хийхийг шийднэ → stdout: skip | redeploy | build
#   build     — Yahoo-гийн үнээр шинэ санаа гаргаж нийтэлнэ
#   redeploy  — gh-pages дээрх бэлэн хувилбарыг сайт руу дахин гаргана (сайт түүнээс хоцорсон)
#   skip      — сайт шинэ, хийх зүйлгүй
#
# GitHub товлосон ажиллагааг баталгаатай эхлүүлдэггүй: цагт 1 удаа гэж товлоход бодит байдалд 4–8 цагт 1 удаа
# эхэлж байсан. Тиймээс workflow-ийг 10 минут тутам товлож, шинэчлэх шаардлагагүй үед энд шууд зогсооно.
#
# Орчны хувьсагч: EVENT (schedule | workflow_dispatch), FORCE (true бол заавал build), AUTHOR ба AGE (gh-pages-ийн
# сүүлийн commit-ийн зохиогч, нас секундээр), BRANCH_AT ба LIVE_AT (gh-pages ба сайтын api/mode.json → exported_at).
set -euo pipefail

PC_FRESH_S=7200      # компьютерийн нийтлэл (MT5-ийн үнэ) ийм хугацаанд Yahoo-гоос давуу
MIN_AGE_S=3000       # 50 минутаас залуу хувилбарыг дахин тооцохгүй

AGE=${AGE:-999999}
publish_if_behind() {
  if [ -n "${BRANCH_AT:-}" ] && [ "${BRANCH_AT:-}" = "${LIVE_AT:-}" ]; then echo skip; else echo redeploy; fi
}

if [ "${FORCE:-false}" = "true" ]; then
  echo build
elif [ "${AUTHOR:-none}" = "fxbot-publisher" ] && [ "$AGE" -lt "$PC_FRESH_S" ]; then
  # Гараар эхлүүлсэн бол хүлээлгүй дахин гаргана
  if [ "${EVENT:-schedule}" = "schedule" ]; then publish_if_behind; else echo redeploy; fi
elif [ "${EVENT:-schedule}" = "schedule" ] && [ "$AGE" -lt "$MIN_AGE_S" ]; then
  publish_if_behind
else
  echo build
fi
